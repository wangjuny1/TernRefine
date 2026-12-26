"""Quantized-Point Gradient Projection (QGP).

Eq. (16)/(18) scores and the Eq. (20) best legal relocation per group, shared
by the ordinary-affine and PT2 paths.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import torch

from .types import AffineCode, AffineEdit


def qgp_score(
    donor_gradient: float,
    receiver_gradient: float,
    mu: float,
    alpha: float,
    donor_sign: int,
    receiver_sign: int,
) -> float:
    """Return ``-<G, Delta Q>`` for one legal donor/receiver relocation."""

    if donor_sign not in (-1, 1) or receiver_sign not in (-1, 1):
        raise ValueError("side labels must be -1 or +1")
    if alpha <= 0 or not all(map(math.isfinite, (donor_gradient, receiver_gradient, alpha, mu))):
        raise ValueError("expected finite gradients and codebook with positive scale")
    del mu  # the affine offset cancels exactly from Delta Q
    return float(alpha) * (
        float(donor_gradient) * int(donor_sign)
        - float(receiver_gradient) * int(receiver_sign)
    )


def receiver_signs_for_code(code: AffineCode) -> torch.Tensor:
    """Return frozen candidate side labels for center-state receivers."""

    if code.receiver_signs is not None:
        signs = code.receiver_signs
    else:
        signs = torch.where((code.fp_padded - code.mu) >= 0, 1, -1).to(torch.int8)
    if tuple(signs.shape) != tuple(code.T.shape):
        raise RuntimeError(
            f"receiver_signs shape mismatch: got={tuple(signs.shape)} expected={tuple(code.T.shape)}"
        )
    if (((signs != -1) & (signs != 1)) & code.valid & (code.T == 0)).any():
        raise RuntimeError("invalid frozen receiver sign")
    return signs.to(torch.int8)


def _padded_gradient(code: AffineCode, grad_2d: torch.Tensor) -> torch.Tensor:
    rows, blocks, group = code.T.shape
    if tuple(grad_2d.shape) != tuple(code.original_shape):
        raise RuntimeError(f"gradient shape mismatch: got={tuple(grad_2d.shape)} expected={code.original_shape}")
    if not torch.isfinite(grad_2d).all():
        raise RuntimeError("nonfinite gradient")
    grad = torch.zeros((rows, blocks, group), dtype=torch.float32)
    grad.view(rows, -1)[:, : grad_2d.shape[1]] = grad_2d.detach().float().cpu()
    return grad


def groupwise_qgp_candidates(
    layer: int,
    key: str,
    code: AffineCode,
    grad_2d: torch.Tensor,
    *,
    limit: int | None = None,
) -> List[AffineEdit]:
    """Project each eligible group to its best legal first-order relocation.

    Center receivers use the frozen initializer-supplied side label.
    """

    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    grad = _padded_gradient(code, grad_2d)
    if not (torch.isfinite(code.mu).all() and torch.isfinite(code.alpha).all()):
        raise RuntimeError("nonfinite codebook")
    if not ((code.T == -1) | (code.T == 0) | (code.T == 1)).all():
        raise RuntimeError("non-ternary state")
    rows, blocks, group = code.T.shape
    active = (code.T != 0) & code.valid
    inactive = (code.T == 0) & code.valid
    alpha = code.alpha.float()

    donor_values = alpha * grad * code.T.float()
    donor_values = donor_values.masked_fill(~active, -float("inf"))
    donor_score, donor_idx = donor_values.max(dim=-1)

    receiver_signs = receiver_signs_for_code(code)
    receiver_values = -alpha * grad * receiver_signs.float()
    receiver_values = receiver_values.masked_fill(~inactive, -float("inf"))
    receiver_score, receiver_idx = receiver_values.max(dim=-1)

    scores = donor_score + receiver_score
    eligible = torch.isfinite(scores) & (code.alpha.squeeze(-1) > 0)
    if code.codebook_identifiable is not None:
        identifiable = code.codebook_identifiable.to(dtype=torch.bool)
        if tuple(identifiable.shape) != (rows, blocks):
            raise RuntimeError(
                f"codebook_identifiable shape mismatch: got={tuple(identifiable.shape)} expected={(rows, blocks)}"
            )
        eligible &= identifiable

    edits: List[AffineEdit] = []
    indices = torch.nonzero(eligible.flatten(), as_tuple=True)[0]
    if limit is not None and indices.numel() > limit:
        # Stable order retains the lower (row, block) at the cutoff.
        order = torch.argsort(scores.flatten()[indices], descending=True, stable=True)
        indices = indices[order[:limit]]
    for index in indices.tolist():
        row, block = divmod(index, blocks)
        donor = int(donor_idx[row, block].item())
        receiver = int(receiver_idx[row, block].item())
        donor_sign = int(code.T[row, block, donor].item())
        receiver_sign = int(receiver_signs[row, block, receiver].item())
        score = float(scores[row, block].item())
        exact = qgp_score(
            float(grad[row, block, donor].item()),
            float(grad[row, block, receiver].item()),
            float(code.mu[row, block, 0].item()),
            float(code.alpha[row, block, 0].item()),
            donor_sign,
            receiver_sign,
        )
        # cross-check the factorization against the direct -<G,dQ> score
        if abs(score - exact) > 5e-5 * max(1.0, abs(score), abs(exact)):
            raise RuntimeError(
                f"QGP score mismatch layer={layer} key={key} row={row} group={block}: "
                f"factorized={score} direct={exact}"
            )
        edits.append(
            AffineEdit(
                layer=layer,
                key=key,
                row=int(row),
                block=int(block),
                donor=donor,
                receiver=receiver,
                donor_sign=donor_sign,
                receiver_sign=receiver_sign,
                score=score,
                score_exact=exact,
            )
        )

    edits.sort(
        key=lambda item: (
            -float(item.score), str(item.key), int(item.row), int(item.block),
            int(item.donor), int(item.receiver), int(item.donor_sign), int(item.receiver_sign),
        )
    )
    return edits


def top_candidates_for_code(
    layer: int,
    key: str,
    code: AffineCode,
    grad_2d: torch.Tensor,
    top_k: int,
) -> List[AffineEdit]:
    """Return the highest-scoring groupwise QGP proposals for one module."""

    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    return groupwise_qgp_candidates(layer, key, code, grad_2d, limit=top_k)


def build_top_candidates(
    codes: Dict[int, Dict[str, AffineCode]],
    grads: Dict[int, Dict[str, torch.Tensor]],
    layer: int,
    top_k_per_module: int,
) -> List[AffineEdit]:
    """Build and rank Q/K groupwise proposals for one decoder layer."""

    edits: List[AffineEdit] = []
    for key in ("q", "k"):
        edits.extend(top_candidates_for_code(layer, key, codes[layer][key], grads[layer][key], top_k_per_module))
    edits.sort(
        key=lambda e: (-float(e.score), str(e.key), int(e.row), int(e.block), int(e.donor), int(e.receiver))
    )
    return edits


def rank_edits(edits: Sequence[AffineEdit]) -> List[AffineEdit]:
    """Return a deterministic global QGP ranking."""

    return sorted(
        edits,
        key=lambda e: (-float(e.score), int(e.layer), str(e.key), int(e.row), int(e.block), int(e.donor), int(e.receiver)),
    )


def padded_gradient_for_code(code: AffineCode, grad_2d: torch.Tensor) -> torch.Tensor:
    """Shape-normalize a gradient for rescoring a frozen proposal pool."""
    return _padded_gradient(code, grad_2d)


def score_existing_affine_edit(
    code: AffineCode,
    grad_2d: torch.Tensor,
    edit: AffineEdit,
) -> float:
    """QGP-score a legal relocation under another gradient.

    Used by the evaluation-point controls, which rescore one frozen proposal
    pool with both the Q-point and the FP-point objective.
    """

    if tuple(grad_2d.shape) != tuple(code.original_shape):
        raise RuntimeError("gradient shape mismatch when rescoring")
    # Only two scalar reads per proposal, even for a large shared Q/FP pool.
    start = edit.block * code.group_size
    if (not 0 <= edit.row < code.original_shape[0] or start < 0 or
            any(not 0 <= j < code.group_size or start + j >= code.original_shape[1]
                for j in (edit.donor, edit.receiver))):
        raise RuntimeError("proposal outside the unpadded weight")
    return qgp_score(
        grad_2d[edit.row, start + edit.donor].float().item(),
        grad_2d[edit.row, start + edit.receiver].float().item(),
        code.mu[edit.row, edit.block, 0].item(),
        code.alpha[edit.row, edit.block, 0].item(),
        edit.donor_sign,
        edit.receiver_sign,
    )
