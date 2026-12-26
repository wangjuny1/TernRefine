"""Capacity-Preserving Side-State Relocation (CPSR)."""

from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Sequence

from .types import AffineCode, AffineEdit, Relocation


def enumerate_cpsr_moves(
    *,
    layer: int,
    module: str,
    row: int,
    group: int,
    ternary_group: Sequence[int],
    receiver_signs: Sequence[int],
    score_fn: Callable[[int, int, int, int], float],
) -> List[Relocation]:
    """Enumerate every legal same-group donor/receiver relocation."""

    if len(receiver_signs) != len(ternary_group):
        raise ValueError("receiver_signs must have the same length as ternary_group")
    if any(x not in (-1, 0, 1) for x in ternary_group):
        raise ValueError("invalid ternary index")
    donors = [(i, int(v)) for i, v in enumerate(ternary_group) if int(v) in (-1, 1)]
    receivers = [i for i, v in enumerate(ternary_group) if int(v) == 0]
    moves: List[Relocation] = []
    for donor, donor_sign in donors:
        for receiver in receivers:
            receiver_sign = receiver_signs[receiver]
            if receiver_sign not in (-1, 1):
                raise ValueError("receiver_signs for center receivers must be -1 or +1")
            moves.append(
                Relocation(
                    layer=layer,
                    module=module,
                    row=row,
                    group=group,
                    donor=donor,
                    receiver=receiver,
                    donor_sign=donor_sign,
                    receiver_sign=receiver_sign,
                    score=float(score_fn(donor, receiver, donor_sign, receiver_sign)),
                )
            )
    return moves


def apply_relocations(state: List[int], moves: Iterable[Relocation]) -> List[int]:
    """Apply compatible CPSR moves to a one-dimensional ternary state copy."""

    if any(x not in (-1, 0, 1) for x in state):
        raise ValueError("invalid ternary index")
    out = [int(x) for x in state]
    touched: set[int] = set()
    initial_side_count = sum(int(x) != 0 for x in out)
    for move in moves:
        if not (0 <= move.donor < len(out) and 0 <= move.receiver < len(out)):
            raise ValueError("move outside the group")
        if move.donor_sign not in (-1, 1) or move.receiver_sign not in (-1, 1):
            raise ValueError("side labels must be -1 or +1")
        if move.donor in touched or move.receiver in touched:
            raise ValueError("incompatible CPSR moves touch the same coordinate")
        if move.donor == move.receiver:
            raise ValueError("donor and receiver must be distinct")
        if out[move.donor] != int(move.donor_sign):
            raise ValueError("donor state does not match the registered move")
        if out[move.receiver] != 0:
            raise ValueError("receiver is not a center-state coordinate")
        out[move.donor] = 0
        out[move.receiver] = int(move.receiver_sign)
        touched.add(move.donor)
        touched.add(move.receiver)
    if sum(int(x) != 0 for x in out) != initial_side_count:
        raise RuntimeError("CPSR side-state cardinality changed")
    return out


def changed_coordinates_1d(before: Sequence[int], after: Sequence[int]) -> int:
    """Count changed ternary coordinates in two equal-length 1-D states."""

    if len(before) != len(after):
        raise ValueError("states must have equal length")
    return sum(int(a) != int(b) for a, b in zip(before, after))


def validate_edits(codes: Dict[int, Dict[str, AffineCode]], edits: Sequence[AffineEdit]) -> None:
    """Check all moves against Q0 before any indexed write, including PT2."""
    used: set[tuple] = set()
    for edit in edits:
        if edit.layer not in codes or edit.key not in codes[edit.layer]:
            raise RuntimeError(f"edit targets unknown module: layer={edit.layer} key={edit.key}")
        code = codes[edit.layer][edit.key]
        state = code.T
        if edit.donor == edit.receiver:
            raise RuntimeError(f"donor equals receiver for edit {edit}")
        if not (0 <= edit.row < code.T.shape[0] and 0 <= edit.block < code.T.shape[1]):
            raise RuntimeError(f"edit group index is out of range: {edit}")
        if not (0 <= edit.donor < code.T.shape[2] and 0 <= edit.receiver < code.T.shape[2]):
            raise RuntimeError(f"edit coordinate is out of range: {edit}")
        for pos, role in ((edit.donor, "donor"), (edit.receiver, "receiver")):
            coord = (edit.layer, edit.key, edit.row, edit.block, int(pos))
            if coord in used:
                raise RuntimeError(f"coordinate reused by CPSR patch ({role}): {coord}")
            if not bool(code.valid[edit.row, edit.block, pos].item()):
                raise RuntimeError(f"{role} is outside the valid weight shape: {coord}")
        if code.codebook_identifiable is not None:
            mask = code.codebook_identifiable
            if tuple(mask.shape) != tuple(code.T.shape[:2]):
                raise RuntimeError(
                    "codebook_identifiable shape mismatch: "
                    f"got={tuple(mask.shape)} expected={tuple(code.T.shape[:2])}"
                )
            if not bool(mask[edit.row, edit.block].item()):
                raise RuntimeError(f"edit targets non-identifiable codebook group: {edit}")
        current_donor = state[edit.row, edit.block, edit.donor].item()
        current_receiver = state[edit.row, edit.block, edit.receiver].item()
        if current_donor not in (-1, 1) or current_donor != edit.donor_sign:
            raise RuntimeError(f"donor is not the declared occupied side state for edit {edit}")
        if current_receiver != 0:
            raise RuntimeError(f"receiver is not a center state for edit {edit}")
        if edit.receiver_sign not in (-1, 1):
            raise RuntimeError(f"receiver_sign must be +/-1 for edit {edit}")
        r, b, j = edit.row, edit.block, edit.receiver
        alpha = code.alpha[r, b, 0].item()
        mu = code.mu[r, b, 0].item()
        if not (math.isfinite(alpha) and alpha > 0 and math.isfinite(mu)):
            raise RuntimeError("invalid frozen codebook")
        sign = (code.receiver_signs[r, b, j].item() if code.receiver_signs is not None
                else (1 if code.fp_padded[r, b, j].item() >= mu else -1))
        if edit.receiver_sign != sign:
            raise RuntimeError(f"receiver label disagrees with the frozen initializer: {edit}")
        used.add((edit.layer, edit.key, edit.row, edit.block, int(edit.donor)))
        used.add((edit.layer, edit.key, edit.row, edit.block, int(edit.receiver)))


def apply_affine_edits(
    codes: Dict[int, Dict[str, AffineCode]],
    edits: Sequence[AffineEdit],
) -> Dict[int, Dict[str, "object"]]:
    """Apply a coordinate-disjoint CPSR patch to grouped tensor states."""

    validate_edits(codes, edits)
    states = {
        layer: {key: code.T.clone() for key, code in layer_codes.items()}
        for layer, layer_codes in codes.items()
    }
    for edit in edits:
        state = states[edit.layer][edit.key]
        state[edit.row, edit.block, edit.donor] = 0
        state[edit.row, edit.block, edit.receiver] = int(edit.receiver_sign)

    violations = cardinality_violations(codes, states)
    if violations:
        raise RuntimeError(f"CPSR side-state cardinality changed in {violations} group(s)")
    return states


def cardinality_violations(codes: Dict[int, Dict[str, AffineCode]], states: Dict[int, Dict[str, object]]) -> int:
    """Count quantization groups whose exact side-state count changed."""

    violations = 0
    for layer, layer_codes in codes.items():
        for key, code in layer_codes.items():
            before = code.T.abs().sum(dim=-1)
            after = states[layer][key].abs().sum(dim=-1)
            violations += int((before != after).sum().item())
    return violations


def changed_affine_coordinates(codes: Dict[int, Dict[str, AffineCode]], states: Dict[int, Dict[str, object]]) -> int:
    """Count model-scale ternary coordinates changed by a patch."""

    return sum(
        int((states[layer][key] != code.T).sum().item())
        for layer, layer_codes in codes.items()
        for key, code in layer_codes.items()
    )


def changed_coordinates(before, after) -> int:
    """Count changed coordinates for either 1-D states or grouped affine states."""

    if isinstance(before, dict) and isinstance(after, dict):
        return changed_affine_coordinates(before, after)
    return changed_coordinates_1d(before, after)
