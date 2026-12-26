"""One fixed ranking, a disjoint selection loss and an exact occupancy audit."""

import torch

from ternrefine.adapters.affine import make_affine_code
from ternrefine.method import (
    APGPoint, affine_weight, apg_first_non_improvement, apply_affine_edits,
    cardinality_violations, changed_coordinates, groupwise_qgp_candidates,
    select_layer_balanced_prefix,
)


def main():
    # Two artificial groups with nonzero centers. No language model or data needed.
    code = make_affine_code(torch.tensor([[5., 3., 1., 3., 4., 2., 0., 2.]]), 4, 0.75)
    codes = {0: {"q": code}}
    q0 = affine_weight(code).requires_grad_()
    fit_target = torch.tensor([[3., 5., 1., 3., 3., 3., 0., 2.]])
    selection_target = torch.tensor([[3., 5., 1., 3., 4., 2., 0., 2.]])
    grad, = torch.autograd.grad((q0 - fit_target).square().sum(), q0)
    ranking = {0: groupwise_qgp_candidates(0, "q", code, grad)}
    curve = []
    for k in (0, 1, 2):
        edits = select_layer_balanced_prefix(ranking, k, [0])
        states = apply_affine_edits(codes, edits)
        assert cardinality_violations(codes, states) == 0
        changed = changed_coordinates(codes, states)
        assert changed == 2 * len(edits)
        weight = affine_weight(code, states[0]["q"])
        loss = float((weight - selection_target).square().sum())
        curve.append(APGPoint(k, loss, len(edits), changed))
        print(f"K={k}  selection loss={loss:.1f}  changed coordinates={changed}")
        best = apg_first_non_improvement(curve)
        if best.patch_size != k:
            break
    print(f"Selected K={best.patch_size}  |  group counts preserved")
    assert best.patch_size == 1


if __name__ == "__main__":
    main()
