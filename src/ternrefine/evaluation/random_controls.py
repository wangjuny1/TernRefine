"""Budget-matched random controls inside the same frozen CPSR action space."""

from __future__ import annotations

import random
from typing import Dict, List, Sequence

import torch

from ternrefine.method import AffineCode, AffineEdit, receiver_signs_for_code


def random_edits(
    codes: Dict[int, Dict[str, AffineCode]],
    selected_layers: Sequence[int],
    count_per_layer: int,
    seed: int,
) -> List[AffineEdit]:
    """Sample one legal relocation per group without coordinate reuse."""

    if count_per_layer < 0:
        raise ValueError("count_per_layer must be non-negative")
    rng = random.Random(int(seed))
    out: List[AffineEdit] = []
    for layer in selected_layers:
        groups = []
        for key in ("q", "k"):
            code = codes[int(layer)][key]
            rows, blocks, _ = code.T.shape
            receiver_signs = receiver_signs_for_code(code)
            mask = code.codebook_identifiable
            if mask is not None and tuple(mask.shape) != (rows, blocks):
                raise RuntimeError(
                    f"codebook_identifiable shape mismatch: got={tuple(mask.shape)} expected={(rows, blocks)}"
                )
            for row in range(rows):
                for block in range(blocks):
                    if mask is not None and not bool(mask[row, block].item()):
                        continue
                    if float(code.alpha[row, block, 0].item()) <= 0.0:
                        continue
                    valid = code.valid[row, block]
                    donors = torch.where((code.T[row, block] != 0) & valid)[0].tolist()
                    receivers = torch.where((code.T[row, block] == 0) & valid)[0].tolist()
                    if donors and receivers:
                        groups.append((key, row, block, donors, receivers, receiver_signs))
        if len(groups) < count_per_layer:
            raise RuntimeError(
                f"cannot build matched random patch for layer={layer}: "
                f"requested={count_per_layer} eligible_groups={len(groups)}"
            )
        rng.shuffle(groups)
        for key, row, block, donors, receivers, receiver_signs in groups[:count_per_layer]:
            code = codes[int(layer)][key]
            donor = int(rng.choice(donors))
            receiver = int(rng.choice(receivers))
            out.append(
                AffineEdit(
                    layer=int(layer),
                    key=key,
                    row=int(row),
                    block=int(block),
                    donor=donor,
                    receiver=receiver,
                    donor_sign=int(code.T[row, block, donor].item()),
                    receiver_sign=int(receiver_signs[row, block, receiver].item()),
                    score=0.0,
                    score_exact=0.0,
                )
            )
    return out
