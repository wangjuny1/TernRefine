import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from ternrefine import (
    APGPoint,
    apply_relocations,
    apg_first_non_improvement,
    changed_coordinates,
    enumerate_cpsr_moves,
    qgp_score,
)

from ternrefine.method import (
    AffineCode,
    AffineEdit,
    apply_affine_edits,
    top_candidates_for_code,
)
from ternrefine.evaluation.data import tokenize_text
from ternrefine.evaluation.random_controls import random_edits
from ternrefine.pt2.checkpoint import load_full_pt2_state
from ternrefine.pt2.artifacts import load_detached_artifacts
from ternrefine.pt2.codebook import decode_final_pt2_codebook
from ternrefine.pt2.export import save_detached_artifacts
from ternrefine.pt2.patching import apply_exact_qk_patch


class CoreTest(unittest.TestCase):
    def test_cpsr_preserves_side_cardinality(self):
        state = [1, 0, -1, 0]
        moves = enumerate_cpsr_moves(
            layer=0,
            module="q",
            row=0,
            group=0,
            ternary_group=state,
            receiver_signs=[1, -1, 1, -1],
            score_fn=lambda donor, receiver, donor_sign, receiver_sign: 0.0,
        )
        self.assertEqual(len(moves), 4)
        after = apply_relocations(state, [moves[0]])
        self.assertEqual(sum(abs(x) for x in state), sum(abs(x) for x in after))
        self.assertEqual(changed_coordinates(state, after), 2)

    def test_apg_first_non_improvement(self):
        curve = [
            APGPoint(1, 3.0, 1, 2),
            APGPoint(2, 2.8, 2, 4),
            APGPoint(4, 2.85, 4, 8),
        ]
        self.assertEqual(apg_first_non_improvement(curve).patch_size, 2)

    def test_apg_can_return_unedited_baseline(self):
        curve = [
            APGPoint(0, 2.0, 0, 0),
            APGPoint(1, 2.1, 1, 2),
        ]
        self.assertEqual(apg_first_non_improvement(curve).patch_size, 0)

    def test_qgp_score_sign(self):
        score = qgp_score(
            donor_gradient=1.0,
            receiver_gradient=-1.0,
            mu=0.0,
            alpha=0.5,
            donor_sign=1,
            receiver_sign=1,
        )
        self.assertGreater(score, 0.0)

    def test_frozen_receiver_sign_overrides_fp_residual(self):
        code = AffineCode(
            mu=torch.zeros((1, 1, 1)),
            alpha=torch.ones((1, 1, 1)),
            T=torch.tensor([[[1, 0]]], dtype=torch.int8),
            valid=torch.tensor([[[True, True]]]),
            original_shape=(1, 2),
            group_size=2,
            fp_padded=torch.tensor([[[0.5, 0.5]]]),
            receiver_signs=torch.tensor([[[1, -1]]], dtype=torch.int8),
        )
        grad = torch.tensor([[1.0, -10.0]])
        edits = top_candidates_for_code(0, "q", code, grad, top_k=1)
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0].receiver_sign, -1)

    def test_pt2_sidecar_requires_receiver_sign_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = Path(tmp)
            (sidecar / "model").mkdir()
            payload = {
                "format": "TernRefine_PT2_TERNARY_SIDECAR_V3",
                "modules": {
                    "0.q": {
                        "layer": 0,
                        "key": "q",
                        "T": torch.tensor([[[1, 0]]], dtype=torch.int8),
                        "mu": torch.zeros((1, 1, 1)),
                        "alpha": torch.ones((1, 1, 1)),
                        "valid": torch.tensor([[[True, True]]]),
                        "original_shape": (1, 2),
                        "group_size": 2,
                        "ssr_perm": torch.tensor([0, 1]),
                    }
                },
            }
            torch.save(payload, sidecar / "ternary_state.pt")
            torch.save({0: {"q": torch.zeros((1, 2))}}, sidecar / "fp_qk.pt")
            torch.save({0: {"q": torch.zeros((1, 2))}}, sidecar / "model" / "qk_checkpoint.pt")
            with self.assertRaisesRegex(RuntimeError, "receiver_signs"):
                load_detached_artifacts(sidecar)

    def test_v3_sidecar_export_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            code = AffineCode(
                mu=torch.zeros((1, 1, 1)),
                alpha=torch.ones((1, 1, 1)),
                T=torch.tensor([[[1, 0]]], dtype=torch.int8),
                valid=torch.tensor([[[True, True]]]),
                original_shape=(1, 2),
                group_size=2,
                fp_padded=torch.tensor([[[1.0, 0.0]]]),
                receiver_signs=torch.tensor([[[1, -1]]], dtype=torch.int8),
                codebook_identifiable=torch.tensor([[True]]),
            )
            args = SimpleNamespace(
                sidecar_dir_name="sidecar", run_id="test", pt2_root="external/pt2", model="llama2-7b"
            )
            save_detached_artifacts(
                out,
                args,
                {0: {"q": code}},
                {0: {"q": torch.tensor([0, 1])}},
                {0: {"q": torch.tensor([[1.0, 0.0]])}},
                {0: {"q": torch.tensor([[1.0, 0.0]])}},
                {
                    "pass": True,
                    "qk_module_count": 1,
                    "max_capture_codebook_residual": 0.0,
                    "max_final_qt_decode_residual": 0.0,
                    "max_final_vs_capture_q_residual": 0.0,
                },
            )
            codes, perms, checkpoint = load_detached_artifacts(out / "sidecar")
            self.assertTrue(torch.equal(codes[0]["q"].T, code.T))
            self.assertTrue(torch.equal(codes[0]["q"].receiver_signs, code.receiver_signs))
            self.assertTrue(torch.equal(perms[0]["q"], torch.tensor([0, 1])))
            self.assertTrue(torch.equal(checkpoint[0]["q"], torch.tensor([[1.0, 0.0]])))

    def test_final_q_t_decode_recovers_post_aga_codebook(self):
        # Simulate the PT2 structure that motivated this regression test:
        # the last ITF scale is 1.0, but the final AGA-returned Q uses
        # mu=0.25 and alpha=2.0 with the same frozen T.
        T = torch.tensor([[-1, 0, 1, 0]], dtype=torch.int8)
        q_final = 0.25 + 2.0 * T.float()
        mu, alpha, identifiable, residual = decode_final_pt2_codebook(
            q_final,
            T,
            fallback_alpha=torch.tensor([1.0]),
        )
        self.assertTrue(bool(identifiable.item()))
        self.assertAlmostEqual(float(mu.item()), 0.25, places=7)
        self.assertAlmostEqual(float(alpha.item()), 2.0, places=7)
        self.assertLessEqual(float(residual.max().item()), 1e-7)
        self.assertTrue(torch.allclose(mu + alpha * T.float(), q_final, atol=1e-7, rtol=0.0))

    def test_single_state_codebook_is_marked_non_identifiable(self):
        T = torch.zeros((1, 4), dtype=torch.int8)
        q_final = torch.full((1, 4), 0.375)
        mu, alpha, identifiable, residual = decode_final_pt2_codebook(
            q_final,
            T,
            fallback_alpha=torch.tensor([0.5]),
        )
        self.assertFalse(bool(identifiable.item()))
        self.assertAlmostEqual(float(mu.item()), 0.375, places=7)
        self.assertGreater(float(alpha.item()), 0.0)
        self.assertLessEqual(float(residual.max().item()), 1e-7)

    def test_non_identifiable_group_is_excluded_from_candidates(self):
        code = AffineCode(
            mu=torch.zeros((1, 1, 1)),
            alpha=torch.ones((1, 1, 1)),
            T=torch.tensor([[[1, 0]]], dtype=torch.int8),
            valid=torch.tensor([[[True, True]]]),
            original_shape=(1, 2),
            group_size=2,
            fp_padded=torch.zeros((1, 1, 2)),
            receiver_signs=torch.tensor([[[1, -1]]], dtype=torch.int8),
            codebook_identifiable=torch.tensor([[False]]),
        )
        edits = top_candidates_for_code(0, "q", code, torch.tensor([[1.0, -1.0]]), top_k=1)
        self.assertEqual(edits, [])

    def test_v3_sidecar_requires_codebook_identifiable_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = Path(tmp)
            (sidecar / "model").mkdir()
            payload = {
                "format": "TernRefine_PT2_TERNARY_SIDECAR_V3",
                "modules": {
                    "0.q": {
                        "layer": 0,
                        "key": "q",
                        "T": torch.tensor([[[1, 0]]], dtype=torch.int8),
                        "mu": torch.zeros((1, 1, 1)),
                        "alpha": torch.ones((1, 1, 1)),
                        "valid": torch.tensor([[[True, True]]]),
                        "receiver_signs": torch.tensor([[[1, -1]]], dtype=torch.int8),
                        "original_shape": (1, 2),
                        "group_size": 2,
                        "ssr_perm": torch.tensor([0, 1]),
                    }
                },
            }
            torch.save(payload, sidecar / "ternary_state.pt")
            torch.save({0: {"q": torch.zeros((1, 2))}}, sidecar / "fp_qk.pt")
            torch.save({0: {"q": torch.zeros((1, 2))}}, sidecar / "model" / "qk_checkpoint.pt")
            with self.assertRaisesRegex(RuntimeError, "codebook_identifiable"):
                load_detached_artifacts(sidecar)

    def test_random_control_is_coordinate_disjoint_and_capacity_preserving(self):
        def make_code():
            return AffineCode(
                mu=torch.zeros((1, 2, 1)),
                alpha=torch.ones((1, 2, 1)),
                T=torch.tensor([[[1, 0], [-1, 0]]], dtype=torch.int8),
                valid=torch.ones((1, 2, 2), dtype=torch.bool),
                original_shape=(1, 4),
                group_size=2,
                fp_padded=torch.tensor([[[0.5, -0.5], [-0.5, 0.5]]]),
                receiver_signs=torch.tensor([[[1, -1], [-1, 1]]], dtype=torch.int8),
                codebook_identifiable=torch.ones((1, 2), dtype=torch.bool),
            )

        codes = {0: {"q": make_code(), "k": make_code()}}
        edits = random_edits(codes, [0], count_per_layer=4, seed=1)
        self.assertEqual(len(edits), 4)
        coords = []
        groups = []
        for edit in edits:
            groups.append((edit.layer, edit.key, edit.row, edit.block))
            coords.extend([
                (edit.layer, edit.key, edit.row, edit.block, edit.donor),
                (edit.layer, edit.key, edit.row, edit.block, edit.receiver),
            ])
        self.assertEqual(len(groups), len(set(groups)))
        self.assertEqual(len(coords), len(set(coords)))

        states = apply_affine_edits(codes, edits)
        changed = sum(
            int((states[layer][key] != code.T).sum().item())
            for layer, layer_codes in codes.items()
            for key, code in layer_codes.items()
        )
        self.assertEqual(changed, 8)
        for key, code in codes[0].items():
            self.assertTrue(torch.equal(code.T.abs().sum(dim=-1), states[0][key].abs().sum(dim=-1)))

    def test_pt2_random_control_excludes_non_identifiable_groups(self):
        def make_code(mask):
            return AffineCode(
                mu=torch.zeros((1, 2, 1)),
                alpha=torch.ones((1, 2, 1)),
                T=torch.tensor([[[1, 0], [-1, 0]]], dtype=torch.int8),
                valid=torch.ones((1, 2, 2), dtype=torch.bool),
                original_shape=(1, 4),
                group_size=2,
                fp_padded=torch.zeros((1, 2, 2)),
                receiver_signs=torch.tensor([[[1, -1], [-1, 1]]], dtype=torch.int8),
                codebook_identifiable=torch.tensor([mask], dtype=torch.bool),
            )

        codes = {0: {
            "q": make_code([True, False]),
            "k": make_code([True, False]),
        }}
        edits = random_edits(codes, [0], count_per_layer=2, seed=3)
        self.assertEqual(len(edits), 2)
        self.assertTrue(all(edit.block == 0 for edit in edits))
        self.assertEqual(len({(edit.key, edit.row, edit.block) for edit in edits}), 2)

    def test_apply_affine_edits_rejects_coordinate_reuse(self):
        code = AffineCode(
            mu=torch.zeros((1, 1, 1)),
            alpha=torch.ones((1, 1, 1)),
            T=torch.tensor([[[1, 0, 0]]], dtype=torch.int8),
            valid=torch.ones((1, 1, 3), dtype=torch.bool),
            original_shape=(1, 3),
            group_size=3,
            fp_padded=torch.zeros((1, 1, 3)),
            receiver_signs=torch.tensor([[[1, 1, -1]]], dtype=torch.int8),
            codebook_identifiable=torch.ones((1, 1), dtype=torch.bool),
        )
        codes = {0: {"q": code}}
        edits = [
            AffineEdit(0, "q", 0, 0, 0, 1, 1, 1, 0.0),
            AffineEdit(0, "q", 0, 0, 0, 2, 1, -1, 0.0),
        ]
        with self.assertRaisesRegex(RuntimeError, "coordinate reused|donor is not"):
            apply_affine_edits(codes, edits)

    def test_full_pt2_loader_requires_complete_decoder_module_set(self):
        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(2, 2, bias=False)
                self.k_proj = torch.nn.Linear(2, 2, bias=False)
                self.v_proj = torch.nn.Linear(2, 2, bias=False)
                self.o_proj = torch.nn.Linear(2, 2, bias=False)

        class MLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.up_proj = torch.nn.Linear(2, 2, bias=False)
                self.gate_proj = torch.nn.Linear(2, 2, bias=False)
                self.down_proj = torch.nn.Linear(2, 2, bias=False)

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = Attention()
                self.mlp = MLP()

        class Inner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer()])

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Inner()

        names = [
            "self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj",
            "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj",
        ]
        rows = {}
        for idx, name in enumerate(names):
            rows[f"0.{name}"] = {
                "layer": 0,
                "name": name,
                "encoding": "raw_weight",
                "weight": torch.full((2, 2), float(idx + 1)),
            }
        payload = {
            "format": "TernRefine_PT2_FULL_STATE_V2_MIXED",
            "modules": rows,
            "module_count": 7,
            "ternary_module_count": 0,
            "raw_module_count": 7,
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "full.pt"
            torch.save(payload, path)
            info = load_full_pt2_state(Model(), path)
            self.assertTrue(info["full_state_complete"])
            self.assertEqual(info["module_count"], 7)
            self.assertEqual(info["expected_module_count"], 7)
            self.assertEqual(len(info["full_state_sha256"]), 64)

            incomplete = dict(payload)
            incomplete["modules"] = dict(rows)
            incomplete["modules"].pop("0.mlp.down_proj")
            incomplete["module_count"] = 6
            incomplete["raw_module_count"] = 6
            bad_path = Path(tmp) / "partial.pt"
            torch.save(incomplete, bad_path)
            with self.assertRaisesRegex(RuntimeError, "incomplete PT2 full-state checkpoint"):
                load_full_pt2_state(Model(), bad_path)

            unknown = {
                **payload,
                "modules": {key: dict(value) for key, value in rows.items()},
            }
            unknown["modules"]["0.self_attn.q_proj"]["encoding"] = "garbage"
            unknown_path = Path(tmp) / "unknown_encoding.pt"
            torch.save(unknown, unknown_path)
            with self.assertRaisesRegex(RuntimeError, "unsupported PT2 module encoding"):
                load_full_pt2_state(Model(), unknown_path)

            nonpositive = {
                **payload,
                "modules": {key: dict(value) for key, value in rows.items()},
                "ternary_module_count": 1,
                "raw_module_count": 6,
            }
            nonpositive["modules"]["0.self_attn.q_proj"] = {
                "layer": 0,
                "name": "self_attn.q_proj",
                "encoding": "ternary",
                "T": torch.tensor([[[1, 0]], [[-1, 0]]], dtype=torch.int8),
                "mu": torch.zeros((2, 1, 1), dtype=torch.float32),
                "alpha": -torch.ones((2, 1, 1), dtype=torch.float32),
                "perm": torch.tensor([0, 1], dtype=torch.long),
                "original_shape": (2, 2),
            }
            nonpositive_path = Path(tmp) / "nonpositive_alpha.pt"
            torch.save(nonpositive, nonpositive_path)
            with self.assertRaisesRegex(RuntimeError, "non-positive PT2 alpha"):
                load_full_pt2_state(Model(), nonpositive_path)

    def test_tokenize_text_rejects_insufficient_tokens(self):
        class TinyTokenizer:
            def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
                del text, add_special_tokens, return_tensors
                return {"input_ids": torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)}

        tokenizer = TinyTokenizer()
        with self.assertRaisesRegex(RuntimeError, "not enough real tokens"):
            tokenize_text(
                tokenizer,
                "ignored",
                n_batches=1,
                batch_size=1,
                seq_len=5,
                offset=0,
                allow_repeat=False,
            )

        repeated = tokenize_text(
            tokenizer,
            "ignored",
            n_batches=1,
            batch_size=1,
            seq_len=5,
            offset=0,
            allow_repeat=True,
        )
        self.assertEqual(len(repeated), 1)
        self.assertEqual(tuple(repeated[0].shape), (1, 6))

    def test_exact_q0_patch_changes_only_selected_weight_coordinates(self):
        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(2, 1, bias=False)
                self.k_proj = torch.nn.Linear(2, 1, bias=False)

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = Attention()

        class Inner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer()])

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Inner()

        model = Model()
        q0 = torch.tensor([[10.0, 20.0]])
        model.model.layers[0].self_attn.q_proj.weight.data.copy_(q0)
        model.model.layers[0].self_attn.k_proj.weight.data.copy_(torch.tensor([[30.0, 40.0]]))
        code = AffineCode(
            mu=torch.zeros((1, 1, 1)),
            alpha=torch.ones((1, 1, 1)),
            T=torch.tensor([[[1, 0]]], dtype=torch.int8),
            valid=torch.tensor([[[True, True]]]),
            original_shape=(1, 2),
            group_size=2,
            fp_padded=torch.zeros((1, 1, 2)),
            receiver_signs=torch.tensor([[[1, -1]]], dtype=torch.int8),
        )
        edit = type(
            "Edit",
            (),
            {
                "layer": 0,
                "key": "q",
                "row": 0,
                "block": 0,
                "donor": 0,
                "receiver": 1,
                "donor_sign": 1,
                "receiver_sign": -1,
            },
        )()
        audit = apply_exact_qk_patch(
            model,
            {0: {"q": code}},
            {0: {"q": torch.tensor([0, 1])}},
            {0: {"q": q0.clone(), "k": torch.tensor([[30.0, 40.0]])}},
            [edit],
        )
        self.assertEqual(audit["actual_weight_changed_coordinates"], 2)
        self.assertEqual(audit["expected_weight_changed_coordinates"], 2)
        self.assertEqual(model.model.layers[0].self_attn.q_proj.weight.tolist(), [[0.0, -1.0]])
        self.assertEqual(model.model.layers[0].self_attn.k_proj.weight.tolist(), [[30.0, 40.0]])


if __name__ == "__main__":
    unittest.main()
