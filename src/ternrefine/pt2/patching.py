"""Exact-Q0 PT2 patch application for selected CPSR relocations."""

from __future__ import annotations

from typing import Dict, Sequence

import torch

from ternrefine.adapters import set_projection_weight, target_qk
from ternrefine.method.cpsr import validate_edits
from ternrefine.method import AffineCode, AffineEdit


def apply_exact_qk_patch(
    model: torch.nn.Module,
    codes: Dict[int, Dict[str, AffineCode]],
    perms: Dict[int, Dict[str, torch.Tensor]],
    qk_checkpoint: Dict[int, Dict[str, torch.Tensor]],
    edits: Sequence[AffineEdit],
) -> Dict[str, object]:
    """Restore the exact saved Q0 and write only selected donor/receiver coordinates.

    Untouched coordinates are kept as stored rather than rebuilt from the
    sidecar ``mu``/``alpha``.
    """
    validate_edits(codes, edits)
    patched: Dict[int, Dict[str, torch.Tensor]] = {
        layer: {key: weight.detach().cpu().clone() for key, weight in values.items()}
        for layer, values in qk_checkpoint.items()
    }
    # Count writes in the deployed dtype. Two FP16 values can round to
    # the same BF16 value even when the checkpoint entries differ.
    dtypes = {layer: {key: ref.module.weight.dtype for key, ref in target_qk(model, layer).items()}
              for layer in patched}
    touched = set()
    rows = []
    for edit in edits:
        code = codes[edit.layer][edit.key]
        perm = perms[edit.layer][edit.key]
        saved = patched[edit.layer][edit.key]
        refs_shape = tuple(int(x) for x in saved.shape)
        for local_idx, new_sign, role in (
            (edit.donor, 0, "donor"),
            (edit.receiver, edit.receiver_sign, "receiver"),
        ):
            permuted_col = int(edit.block * code.group_size + local_idx)
            if permuted_col >= int(code.original_shape[1]):
                raise RuntimeError(f"patch coordinate outside original shape: {edit} role={role}")
            original_col = int(perm[permuted_col].item())
            if not 0 <= original_col < saved.shape[1]:
                raise RuntimeError(f"invalid deployed column: {original_col}")
            coord = (int(edit.layer), str(edit.key), int(edit.row), original_col)
            if coord in touched:
                raise RuntimeError(f"duplicate deployed coordinate in exact Q0 patch: {coord}")
            touched.add(coord)
            value = code.mu[edit.row, edit.block, 0] + code.alpha[edit.row, edit.block, 0] * float(new_sign)
            before = saved[edit.row, original_col].detach().clone()
            saved[edit.row, original_col] = value.to(dtype=saved.dtype)
            after = saved[edit.row, original_col].detach().clone()
            dtype = dtypes[edit.layer][edit.key]
            before, after = before.to(dtype), after.to(dtype)
            if not (torch.isfinite(before) and torch.isfinite(after)):
                raise RuntimeError(f"nonfinite deployed weight at {coord}")
            rows.append({
                "layer": int(edit.layer),
                "key": str(edit.key),
                "row": int(edit.row),
                "permuted_col": int(permuted_col),
                "original_col": int(original_col),
                "role": role,
                "old_value": float(before.float().item()),
                "new_value": float(after.float().item()),
                "changed": bool(after.item() != before.item()),
                "saved_shape": list(refs_shape),
            })
    for layer, values in patched.items():
        refs = target_qk(model, layer)
        for key, weight in values.items():
            set_projection_weight(refs[key], weight)
    actual_changed = sum(row["changed"] for row in rows)
    return {
        "actual_weight_changed_coordinates": int(actual_changed),
        "expected_weight_changed_coordinates": int(2 * len(edits)),
        "exact_q0_restored_before_patch": True,
        "untouched_coordinates_reconstructed": False,
        "per_edit_rows": rows,
    }
