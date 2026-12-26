"""Matched-control helpers for the evaluation-point experiments."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch

from ternrefine.method.types import AffineCode, AffineEdit
from ternrefine.method.cpsr import changed_coordinates

LAYERS = list(range(24))


def finite_metrics(metrics: Dict[str, float]) -> bool:
    return all(math.isfinite(float(value)) for value in metrics.values())


def metric_delta(metrics: Dict[str, float], baseline: Dict[str, float]) -> Dict[str, float]:
    return {key: float(metrics[key] - baseline[key]) for key in metrics}


def edit_id(edit: AffineEdit) -> Tuple[int, str, int, int, int, int]:
    return (
        int(edit.layer), str(edit.key), int(edit.row), int(edit.block),
        int(edit.donor), int(edit.receiver),
    )


def reconstruction_score(code: AffineCode, edit: AffineEdit) -> float:
    """Exact FP-weight squared-error decrease for one legal affine relocation."""

    mu = float(code.mu[edit.row, edit.block, 0].item())
    alpha = float(code.alpha[edit.row, edit.block, 0].item())
    fp_d = float(code.fp_padded[edit.row, edit.block, edit.donor].item())
    fp_r = float(code.fp_padded[edit.row, edit.block, edit.receiver].item())
    q_d_before = mu + alpha * int(edit.donor_sign)
    q_r_before = mu
    q_d_after = mu
    q_r_after = mu + alpha * int(edit.receiver_sign)
    before = (q_d_before - fp_d) ** 2 + (q_r_before - fp_r) ** 2
    after = (q_d_after - fp_d) ** 2 + (q_r_after - fp_r) ** 2
    return float(before - after)


def select_unique_compatible(
    edits,
    total: int,
):
    """Take a coordinate-disjoint prefix from an already ranked legal pool."""
    if total < 0:
        raise ValueError("total must be non-negative")
    if total == 0:
        return []
    selected = []
    used = set()
    for edit in edits:
        donor = (int(edit.layer), str(edit.key), int(edit.row), int(edit.block), int(edit.donor))
        receiver = (int(edit.layer), str(edit.key), int(edit.row), int(edit.block), int(edit.receiver))
        if donor in used or receiver in used:
            continue
        selected.append(edit)
        used.add(donor)
        used.add(receiver)
        if len(selected) >= total:
            break
    return selected


def select_layer_balanced_compatible(
    edits,
    layers,
    per_layer: int,
):
    """Select a coordinate-compatible fixed-budget prefix with equal per-layer counts."""
    selected = []
    used = set()
    if per_layer < 0:
        raise ValueError("per_layer must be non-negative")
    counts = {int(layer): 0 for layer in layers}
    for edit in edits:
        layer = int(edit.layer)
        if layer not in counts or counts[layer] >= per_layer:
            continue
        donor = (layer, str(edit.key), int(edit.row), int(edit.block), int(edit.donor))
        receiver = (layer, str(edit.key), int(edit.row), int(edit.block), int(edit.receiver))
        if donor in used or receiver in used:
            continue
        selected.append(edit)
        used.add(donor)
        used.add(receiver)
        counts[layer] += 1
        if all(counts[int(x)] >= per_layer for x in layers):
            break
    missing = {layer: per_layer - count for layer, count in counts.items() if count < per_layer}
    if missing:
        raise RuntimeError(f"layer-balanced selection could not fill the requested budget: {missing}")
    return selected


__all__ = [
    "LAYERS",
    "changed_coordinates",
    "edit_id",
    "finite_metrics",
    "metric_delta",
    "reconstruction_score",
    "select_unique_compatible",
    "select_layer_balanced_compatible",
]
