"""Regression checks for the public API, controls and result audit."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import unittest

import torch
from torch import nn

from ternrefine.adapters.affine import make_affine_code
from ternrefine.adapters.transformer import target_modules, set_projection_weight
from ternrefine.evaluation.controls import select_unique_compatible, select_layer_balanced_compatible
from ternrefine.method import (
    APGPoint, Relocation, affine_weight, apg_first_non_improvement,
    apply_affine_edits, apply_relocations, codebook_audit,
    groupwise_qgp_candidates, score_existing_affine_edit, top_candidates_for_code,
)

spec = importlib.util.spec_from_file_location("audit", Path(__file__).parents[1] / "scripts/audit_patch.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.code = make_affine_code(torch.tensor([[5., 3., 1., 3., 3.]]), 4, 0.75)
        self.grad = torch.tensor([[2., -1., -2., -1., 9.]])
        self.edit = groupwise_qgp_candidates(0, "q", self.code, self.grad)[0]

    def test_zero_and_negative_budgets(self):
        self.assertEqual(select_unique_compatible([self.edit], 0), [])
        with self.assertRaises(ValueError):
            select_unique_compatible([self.edit], -1)
        with self.assertRaises(ValueError):
            select_layer_balanced_compatible([self.edit], [0], -1)

    def test_negative_index_and_nonternary_state(self):
        with self.assertRaises(ValueError):
            apply_relocations([0, 1], [Relocation(0, "q", 0, 0, -1, 0, 1, 1)])
        with self.assertRaises(ValueError):
            apply_relocations([0.5, 1], [])

    def test_frozen_receiver(self):
        with self.assertRaises(RuntimeError):
            apply_affine_edits({0: {"q": self.code}}, [replace(self.edit, receiver_sign=-1)])

    def test_fractional_state_is_illegal(self):
        state = self.code.T.float()
        state[0, 0, 1] = 0.5
        self.assertEqual(codebook_audit(self.code, state)["num_illegal_states"], 1)

    def test_invalid_gradient(self):
        for grad in (self.grad[:, :-1], torch.ones(1, 8), self.grad * float("nan")):
            with self.assertRaises(RuntimeError):
                groupwise_qgp_candidates(0, "q", self.code, grad)

    def test_invalid_side_label(self):
        self.code.receiver_signs[0, 0, 1] = 0
        with self.assertRaises(RuntimeError):
            groupwise_qgp_candidates(0, "q", self.code, self.grad)

    def test_ties(self):
        self.assertEqual((self.edit.donor, self.edit.receiver), (0, 1))

    def test_group_projection_against_exhaustive_dense_loss(self):
        rng = torch.Generator().manual_seed(37)
        for cols in (6, 11, 13):
            weight = torch.randn(4, cols, generator=rng) + 2
            grad = torch.randn(4, cols, generator=rng)
            code = make_affine_code(weight, 5, 0.75)
            original = affine_weight(code)
            edits = groupwise_qgp_candidates(0, "q", code, grad)
            self.assertEqual(len(edits), int(code.codebook_identifiable.sum()))
            for k in (0, 1, 4, 99):
                self.assertEqual(top_candidates_for_code(0, "q", code, grad, k), edits[:k])
            for edit in edits:
                r, b = edit.row, edit.block
                scores = []
                for d in range(5):
                    for j in range(5):
                        if not (code.T[r,b,d] and code.valid[r,b,j] and code.T[r,b,j] == 0):
                            continue
                        state = code.T.clone()
                        state[r,b,d] = 0
                        state[r,b,j] = code.receiver_signs[r,b,j]
                        delta = affine_weight(code, state) - original
                        scores.append(float(-(grad * delta).sum()))
                self.assertAlmostEqual(edit.score, max(scores), places=5)
                self.assertAlmostEqual(score_existing_affine_edit(code, grad, edit), max(scores), places=5)

    def test_apg_tie_stops_before_later_improvement(self):
        points = [APGPoint(k, v, k, 2*k) for k, v in [(0, 3.), (1, 2.), (2, 2.), (4, 1.)]]
        self.assertEqual(apg_first_non_improvement(points), points[1])

    def test_neox_interleaved_qkv(self):
        fused = nn.Linear(4, 12, bias=False)
        with torch.no_grad():
            fused.weight.copy_(torch.arange(12.)[:, None].expand(12, 4))
        attn = SimpleNamespace(query_key_value=fused, dense=nn.Linear(4, 4))
        model = SimpleNamespace(config=SimpleNamespace(model_type="gpt_neox", hidden_size=4, num_attention_heads=2),
                                gpt_neox=SimpleNamespace(layers=[SimpleNamespace(attention=attn)]))
        refs = target_modules(model, 0)
        self.assertEqual(refs["q"].weight[:, 0].tolist(), [0, 1, 6, 7])
        set_projection_weight(refs["k"], torch.zeros(4, 4))
        self.assertEqual(fused.weight[:, 0].tolist(), [0,1,0,0,4,5,6,7,0,0,10,11])

    def test_audit_does_not_pass_empty_or_corrupt_reports(self):
        for data in ({}, {"status":"complete"}, {"gate":{"no_rerank":"false"}},
                     {"splits":[{"fixed_budget":{"qgp":{"num_edits":2,"changed_coordinates":3}}}]},
                     {"num_relocations":-1, "changed_coordinates":-2},
                     {"num_relocations":1, "changed_coordinates":2, "audit":{"total_illegal_states":1}}):
            self.assertTrue(any(ok is False for _, ok, _ in audit.collect_checks(data)), data)
        valid = {"status":"complete","splits":[{"fixed_budget":{"qgp":{
            "num_edits":2, "changed_coordinates":4, "cardinality_violations":0, "finite":True}}}]}
        self.assertTrue(all(ok for _, ok, _ in audit.collect_checks(valid)))

    def test_resume_configuration(self):
        import tempfile
        from ternrefine.evaluation.runs import prepare_run
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(2):
                prepare_run(Path(tmp), {"allocation": "layer_balanced"})
            with self.assertRaises(ValueError):
                prepare_run(Path(tmp), {"allocation": "global_allocation"})

    def test_spearman_average_ranks(self):
        from examples.eval_point_opt350m import ranks, spearman
        self.assertEqual(ranks([3, 2, 2, 5]).tolist(), [2, 0.5, 0.5, 3])
        self.assertIsNone(spearman([1, 1, 1], [1, 2, 3]))
