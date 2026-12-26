"""Adaptive Patch Growth (APG) selection primitives."""

from __future__ import annotations

from typing import Dict, List, Sequence

import math

from .types import APGPoint, AffineEdit

DEFAULT_APG_GRID = (1, 2, 4, 8, 16, 32, 64)


def apg_first_non_improvement(curve: Sequence[APGPoint]) -> APGPoint:
    """Return the prefix immediately before the first validation non-improvement."""

    if not curve:
        raise ValueError("APG curve is empty")
    previous_k = -1
    for point in curve:
        if int(point.patch_size) < 0 or int(point.patch_size) <= previous_k:
            raise ValueError("APG patch_size values must be non-negative and strictly increasing")
        if not math.isfinite(float(point.validation_loss)):
            raise RuntimeError("APG validation loss must be finite")
        previous_k = int(point.patch_size)

    best = curve[0]
    previous = float(curve[0].validation_loss)
    for point in curve[1:]:
        current = float(point.validation_loss)
        if current >= previous:
            return best
        best = point
        previous = current
    return best


def select_layer_balanced_prefix(
    candidates_by_layer: Dict[int, Sequence[AffineEdit]],
    k: int,
    layers: Sequence[int],
) -> List[AffineEdit]:
    """Build the layer-balanced prefix ``P(K)`` from the fixed layer rankings."""

    if k < 0:
        raise ValueError("k must be non-negative")
    selected: List[AffineEdit] = []
    used_groups: set[tuple[int, str, int, int]] = set()
    used_coordinates: set[tuple[int, str, int, int, int]] = set()
    for layer in layers:
        if layer not in candidates_by_layer:
            raise KeyError(f"missing candidate ranking for layer={layer}")
        if len(candidates_by_layer[layer]) < k:
            raise RuntimeError(
                f"layer={layer} has only {len(candidates_by_layer[layer])} candidates; cannot select K={k}"
            )
        for edit in candidates_by_layer[layer][:k]:
            if int(edit.layer) != int(layer):
                raise RuntimeError(
                    f"candidate ranking is stored under layer={layer} but edit targets layer={edit.layer}"
                )
            group_id = (int(edit.layer), str(edit.key), int(edit.row), int(edit.block))
            if group_id in used_groups:
                raise RuntimeError(f"APG prefix contains more than one relocation from group={group_id}")
            donor = (*group_id, int(edit.donor))
            receiver = (*group_id, int(edit.receiver))
            if donor == receiver or donor in used_coordinates or receiver in used_coordinates:
                raise RuntimeError(f"APG prefix contains incompatible coordinates in group={group_id}")
            used_groups.add(group_id)
            used_coordinates.add(donor)
            used_coordinates.add(receiver)
            selected.append(edit)
    return selected
