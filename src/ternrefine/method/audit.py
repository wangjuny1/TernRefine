"""Ternary-state and patch integrity audits used by all model adapters."""

from __future__ import annotations

from typing import Dict

from .types import AffineCode


def affine_weight(code: AffineCode, state=None):
    """Decode a frozen affine ternary state to its dense weight tensor."""

    T = code.T if state is None else state
    q = code.mu + code.alpha * T.float()
    rows, cols = code.original_shape
    return q.view(rows, -1)[:, :cols].contiguous()


def codebook_audit(code: AffineCode, state=None) -> Dict[str, float]:
    """Check legal ternary indices and exact membership in the frozen codebook."""

    T = code.T if state is None else state
    if tuple(T.shape) != tuple(code.T.shape):
        raise RuntimeError(f"state shape mismatch: got={tuple(T.shape)} expected={tuple(code.T.shape)}")
    q = code.mu + code.alpha * T.float()
    residual = (
        (q - (code.mu - code.alpha)).abs()
        .minimum((q - code.mu).abs())
        .minimum((q - (code.mu + code.alpha)).abs())
    )
    if not q.isfinite().all():
        raise RuntimeError("nonfinite codebook or decoded state")
    illegal = (~((T == -1) | (T == 0) | (T == 1)) | (~code.valid & (T != 0))).sum()
    valid_residual = residual[code.valid]
    return {
        "num_illegal_states": int(illegal.item()),
        "max_codebook_residual": float(valid_residual.max().item()) if valid_residual.numel() else 0.0,
        "side_state_count": int((T.abs()[code.valid] > 0).sum().item()),
    }


def audit_all(codes: Dict[int, Dict[str, AffineCode]], states=None) -> Dict[str, object]:
    """Aggregate codebook/state legality diagnostics across all refined modules."""

    entries: Dict[str, object] = {}
    total_illegal = 0
    max_residual = 0.0
    total_side_states = 0
    for layer, layer_codes in codes.items():
        for key, code in layer_codes.items():
            T = None if states is None else states[layer][key]
            row = codebook_audit(code, T)
            entries[f"L{layer}.{key}"] = row
            total_illegal += int(row["num_illegal_states"])
            max_residual = max(max_residual, float(row["max_codebook_residual"]))
            total_side_states += int(row["side_state_count"])
    return {
        "entries": entries,
        "total_illegal_states": total_illegal,
        "max_codebook_residual": max_residual,
        "side_state_count": total_side_states,
        "total_side_state_count": total_side_states,
    }
