import types
import unittest
import math

import torch

from ternrefine.adapters import (
    apply_affine_patch,
    make_affine_code,
    projection_weight,
    set_projection_weight,
    target_qk,
)
from ternrefine.evaluation.controls import select_layer_balanced_compatible
from ternrefine.evaluation.data import evaluate_nll
from ternrefine.evaluation.gradients import collect_ce_qk_grads
from ternrefine.method import (
    APGPoint,
    AffineEdit,
    apply_affine_edits,
    apg_first_non_improvement,
    cardinality_violations,
    changed_coordinates,
    groupwise_qgp_candidates,
    qgp_score,
    score_existing_affine_edit,
    select_layer_balanced_prefix,
)


class TinySeparateQKLM(torch.nn.Module):
    def __init__(self, vocab=7, hidden=4):
        super().__init__()
        self.config = types.SimpleNamespace(model_type="llama", hidden_size=hidden)
        self.embed = torch.nn.Embedding(vocab, hidden)

        class Attention(torch.nn.Module):
            def __init__(self, hidden):
                super().__init__()
                self.q_proj = torch.nn.Linear(hidden, hidden, bias=False)
                self.k_proj = torch.nn.Linear(hidden, hidden, bias=False)
                self.v_proj = torch.nn.Linear(hidden, hidden, bias=False)
                self.o_proj = torch.nn.Linear(hidden, hidden, bias=False)

        class Layer(torch.nn.Module):
            def __init__(self, hidden):
                super().__init__()
                self.self_attn = Attention(hidden)

        class Inner(torch.nn.Module):
            def __init__(self, hidden):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer(hidden)])

        self.model = Inner(hidden)
        self.head = torch.nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids, use_cache=False):
        del use_cache
        x = self.embed(input_ids)
        attn = self.model.layers[0].self_attn
        h = attn.q_proj(x) + attn.k_proj(x)
        return types.SimpleNamespace(logits=self.head(torch.tanh(h)))


class TinyOPT(torch.nn.Module):
    def __init__(self, hidden=4):
        super().__init__()
        self.config = types.SimpleNamespace(model_type="opt", hidden_size=hidden)

        class Attention(torch.nn.Module):
            def __init__(self, hidden):
                super().__init__()
                self.q_proj = torch.nn.Linear(hidden, hidden, bias=False)
                self.k_proj = torch.nn.Linear(hidden, hidden, bias=False)
                self.v_proj = torch.nn.Linear(hidden, hidden, bias=False)
                self.out_proj = torch.nn.Linear(hidden, hidden, bias=False)

        class Layer(torch.nn.Module):
            def __init__(self, hidden):
                super().__init__()
                self.self_attn = Attention(hidden)

        class Decoder(torch.nn.Module):
            def __init__(self, hidden):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer(hidden)])

        class Inner(torch.nn.Module):
            def __init__(self, hidden):
                super().__init__()
                self.decoder = Decoder(hidden)

        self.model = Inner(hidden)


class AdapterTest(unittest.TestCase):
    def test_groupwise_qgp_matches_direct_score(self):
        weight = torch.tensor([[2.0, 0.2, -1.8, 0.1]], dtype=torch.float32)
        code = make_affine_code(weight, group_size=4, threshold_factor=0.5)
        grad = torch.tensor([[1.0, -0.5, -1.0, 0.25]], dtype=torch.float32)
        candidates = groupwise_qgp_candidates(0, "q", code, grad)
        self.assertEqual(len(candidates), 1)
        edit = candidates[0]
        rescored = score_existing_affine_edit(code, grad, edit)
        self.assertAlmostEqual(edit.score, rescored, places=6)
        direct = qgp_score(
            float(grad[0, edit.donor]),
            float(grad[0, edit.receiver]),
            float(code.mu[0, 0, 0]),
            float(code.alpha[0, 0, 0]),
            edit.donor_sign,
            edit.receiver_sign,
        )
        self.assertAlmostEqual(edit.score, direct, places=6)

    def test_affine_patch_preserves_group_cardinality(self):
        model = TinySeparateQKLM()
        refs = target_qk(model, 0)
        deterministic = torch.tensor(
            [[2.0, 0.1, -2.0, 0.0]] * 4, dtype=torch.float32
        )
        set_projection_weight(refs["q"], deterministic)
        set_projection_weight(refs["k"], deterministic)
        code_q = make_affine_code(projection_weight(refs["q"]), group_size=4, threshold_factor=0.2)
        code_k = make_affine_code(projection_weight(refs["k"]), group_size=4, threshold_factor=0.2)
        codes = {0: {"q": code_q, "k": code_k}}
        grad_q = torch.ones_like(projection_weight(refs["q"]))
        edits = groupwise_qgp_candidates(0, "q", code_q, grad_q)
        self.assertGreater(len(edits), 0)
        states = apply_affine_edits(codes, [edits[0]])
        self.assertEqual(cardinality_violations(codes, states), 0)
        self.assertEqual(changed_coordinates(codes, states), 2)
        apply_affine_patch(model, codes, states)

    def test_layer_balanced_controls_select_disjoint_edits(self):
        rows = {
            0: [AffineEdit(0, "q", 0, i, 0, 1, 1, 1, 10.0 - i) for i in range(3)],
            1: [AffineEdit(1, "q", 0, i, 0, 1, 1, 1, 9.0 - i) for i in range(3)],
        }
        apg = select_layer_balanced_prefix(rows, 2, [0, 1])
        self.assertEqual(len(apg), 4)
        ranked = sorted(rows[0] + rows[1], key=lambda e: -e.score)
        fixed = select_layer_balanced_compatible(ranked, [0, 1], 2)
        self.assertEqual(len(fixed), 4)
        self.assertEqual({layer: sum(e.layer == layer for e in fixed) for layer in (0, 1)}, {0: 2, 1: 2})

    def test_apg_can_return_q0(self):
        curve = [APGPoint(0, 1.0, 0, 0), APGPoint(1, 1.01, 2, 4)]
        self.assertEqual(apg_first_non_improvement(curve).patch_size, 0)

    def test_apg_rejects_nonfinite_validation(self):
        curve = [APGPoint(0, 1.0, 0, 0), APGPoint(1, math.inf, 2, 4)]
        with self.assertRaisesRegex(RuntimeError, "finite"):
            apg_first_non_improvement(curve)

    def test_apg_prefix_rejects_duplicate_group(self):
        duplicate = AffineEdit(0, "q", 0, 0, 0, 1, 1, 1, 1.0)
        rows = {0: [duplicate, AffineEdit(0, "q", 0, 0, 2, 3, -1, 1, 0.5)]}
        with self.assertRaisesRegex(RuntimeError, "more than one relocation"):
            select_layer_balanced_prefix(rows, 2, [0])

    def test_separate_qk_adapter_get_set(self):
        model = TinySeparateQKLM()
        refs = target_qk(model, 0)
        before = projection_weight(refs["q"]).detach().clone()
        replacement = torch.zeros_like(before)
        set_projection_weight(refs["q"], replacement)
        self.assertTrue(torch.equal(projection_weight(refs["q"]).detach(), replacement))
        set_projection_weight(refs["q"], before)

    def test_opt_adapter_get_set(self):
        model = TinyOPT()
        refs = target_qk(model, 0)
        self.assertEqual(set(refs), {"q", "k"})
        self.assertEqual(tuple(projection_weight(refs["q"]).shape), (4, 4))

    def test_gradient_collection_uses_same_qk_adapter(self):
        torch.manual_seed(0)
        model = TinySeparateQKLM()
        batch = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
        grads = collect_ce_qk_grads(model, [batch], [0], torch.device("cpu"), grad_batches=1)
        self.assertEqual(tuple(grads[0]["q"].shape), (4, 4))
        self.assertEqual(tuple(grads[0]["k"].shape), (4, 4))
        self.assertTrue(torch.isfinite(grads[0]["q"]).all())
        self.assertTrue(torch.isfinite(grads[0]["k"]).all())

    def test_unequal_batches_use_token_weighted_loss(self):
        model = TinySeparateQKLM()
        x = torch.tensor([[0, 1, 2], [3, 4, 5], [5, 3, 1]])
        device = torch.device("cpu")
        self.assertAlmostEqual(evaluate_nll(model, [x[:2], x[2:]], device),
                               evaluate_nll(model, [x], device), places=5)

    def test_evaluate_nll_cpu(self):
        torch.manual_seed(0)
        model = TinySeparateQKLM()
        batch = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
        value = evaluate_nll(model, [batch], torch.device("cpu"))
        self.assertTrue(value > 0.0)


if __name__ == "__main__":
    unittest.main()
