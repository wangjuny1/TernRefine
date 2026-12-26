"""PT2 affine-codebook decoding and SSR layout helpers."""

from __future__ import annotations

import hashlib
import math
from typing import Sequence, Tuple

import torch

# PT2 returns FP32 affine-grid values after the final AGA step.
FINAL_CODEBOOK_DECODE_TOL = 1e-6


def normalize_codebook_param(param: torch.Tensor, q: torch.Tensor, name: str) -> torch.Tensor:
    """Normalize PT2 codebook metadata to one value per output row/block."""
    value = param.detach().float().cpu()
    rows = int(q.shape[0])
    if value.numel() == 1:
        return value.reshape(1, 1).expand(rows, 1).clone()
    if tuple(value.shape) == (rows,):
        return value.reshape(rows, 1).clone()
    if tuple(value.shape) == (rows, 1):
        return value.clone()
    if tuple(value.shape) == (1, rows):
        return value.reshape(rows, 1).clone()
    if tuple(value.shape) == tuple(q.shape):
        first = value[:, :1].clone()
        if bool(((value - first).abs() > 1e-6).any().item()):
            raise RuntimeError(f"PT2 {name} is not constant within a quantizer block: shape={tuple(value.shape)}")
        return first
    raise RuntimeError(f"unsupported PT2 {name} shape={tuple(value.shape)} for quantized block shape={tuple(q.shape)}")


def decode_final_pt2_codebook(
    q: torch.Tensor,
    ternary: torch.Tensor,
    fallback_alpha: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode the deployed PT2 affine grid from the returned ``Q`` and frozen ``T``.

    PT2's final AGA stage can update ``alpha``/``mu`` after the last
    ``update_ternary`` call, so the last ITF grid is not necessarily the
    deployed one.  Each returned row satisfies ``Q = mu + alpha * T``, which
    fixes the codewords.

    A row is identifiable once at least two ternary states are observed; a
    single-state row is underdetermined but can never take part in a CPSR move.
    Such rows are reconstructed for their observed state, given the fallback
    scale for the unobserved ones, and marked non-identifiable so candidate
    formation skips them.  Returns ``(mu, alpha, identifiable, residual)``.
    """
    q64 = q.detach().to(dtype=torch.float64, device="cpu")
    t = ternary.detach().to(dtype=torch.int8, device="cpu")
    if q64.ndim != 2 or tuple(q64.shape) != tuple(t.shape):
        raise RuntimeError(f"PT2 final-Q/T shape mismatch q={tuple(q64.shape)} T={tuple(t.shape)}")
    if bool(((t != -1) & (t != 0) & (t != 1)).any().item()):
        raise RuntimeError("PT2 ternary state contains values outside {-1,0,+1}")

    def state_mean(mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        count = mask.sum(dim=1, keepdim=True)
        total = (q64 * mask.to(q64.dtype)).sum(dim=1, keepdim=True)
        mean = total / count.clamp_min(1).to(q64.dtype)
        return mean, count

    neg_mean, neg_count = state_mean(t == -1)
    zero_mean, zero_count = state_mean(t == 0)
    pos_mean, pos_count = state_mean(t == 1)
    has_neg = neg_count > 0
    has_zero = zero_count > 0
    has_pos = pos_count > 0

    identifiable = (has_zero & (has_neg | has_pos)) | (has_neg & has_pos)
    mu = torch.zeros((q64.shape[0], 1), dtype=torch.float64)
    alpha = torch.zeros_like(mu)

    # Center plus both sides.
    mask = (has_zero & has_neg & has_pos).squeeze(1)
    mu[mask] = zero_mean[mask]
    alpha[mask] = 0.5 * ((pos_mean[mask] - zero_mean[mask]) + (zero_mean[mask] - neg_mean[mask]))

    # Center plus positive side only.
    mask = (has_zero & has_pos & ~has_neg).squeeze(1)
    mu[mask] = zero_mean[mask]
    alpha[mask] = pos_mean[mask] - zero_mean[mask]

    # Center plus negative side only.
    mask = (has_zero & has_neg & ~has_pos).squeeze(1)
    mu[mask] = zero_mean[mask]
    alpha[mask] = zero_mean[mask] - neg_mean[mask]

    # Both sides but no center: midpoint and half-gap uniquely identify grid.
    mask = (~has_zero & has_neg & has_pos).squeeze(1)
    mu[mask] = 0.5 * (pos_mean[mask] + neg_mean[mask])
    alpha[mask] = 0.5 * (pos_mean[mask] - neg_mean[mask])

    # Single-state rows are underdetermined but never CPSR-eligible: keep an
    # exact reconstruction of the observed state and a positive fallback scale
    # for the unobserved codewords, which are only needed on reload.
    if fallback_alpha is None:
        fallback = torch.ones_like(mu)
    else:
        fallback = normalize_codebook_param(fallback_alpha, q64.float(), "last_itf_alpha").to(torch.float64)
        fallback = fallback.abs()
        fallback = torch.where(fallback > 1e-12, fallback, torch.ones_like(fallback))

    only_zero = (has_zero & ~has_neg & ~has_pos).squeeze(1)
    mu[only_zero] = zero_mean[only_zero]
    alpha[only_zero] = fallback[only_zero]

    only_pos = (has_pos & ~has_zero & ~has_neg).squeeze(1)
    alpha[only_pos] = fallback[only_pos]
    mu[only_pos] = pos_mean[only_pos] - alpha[only_pos]

    only_neg = (has_neg & ~has_zero & ~has_pos).squeeze(1)
    alpha[only_neg] = fallback[only_neg]
    mu[only_neg] = neg_mean[only_neg] + alpha[only_neg]

    if bool((~(has_neg | has_zero | has_pos)).any().item()):
        raise RuntimeError("PT2 quantizer returned an empty ternary row")

    # the paper's codebook uses alpha_g > 0
    bad_alpha = identifiable & (alpha <= 0)
    if bool(bad_alpha.any().item()):
        rows = torch.where(bad_alpha.squeeze(1))[0].tolist()[:8]
        raise RuntimeError(f"decoded final PT2 codebook has non-positive alpha in identifiable rows {rows}")

    reconstructed = mu + alpha * t.to(torch.float64)
    residual = (reconstructed - q64).abs().amax(dim=1, keepdim=True)
    max_residual = float(residual.max().item()) if residual.numel() else 0.0
    if not math.isfinite(max_residual) or max_residual > FINAL_CODEBOOK_DECODE_TOL:
        raise RuntimeError(
            f"final PT2 Q/T codebook decode residual {max_residual:.3e} exceeds "
            f"tolerance {FINAL_CODEBOOK_DECODE_TOL:.1e}"
        )

    return mu.float(), alpha.float(), identifiable.to(torch.bool), residual.float()


def compose_ssr_perm(columns: int, blocksize: int, local_perms: Sequence[torch.Tensor]) -> torch.Tensor:
    perm = torch.arange(columns, dtype=torch.long)
    expected = (columns + blocksize - 1) // blocksize
    if len(local_perms) != expected:
        raise RuntimeError(f"SSR permutation trace mismatch: got={len(local_perms)} expected={expected}")
    for block_idx, local in enumerate(local_perms):
        col_start = block_idx * blocksize
        remaining = perm[col_start:]
        local = local.to(dtype=torch.long, device=perm.device)
        perm[col_start:] = remaining[local]
    if sorted(perm.tolist()) != list(range(columns)):
        raise RuntimeError("SSR permutation is not a bijection")
    return perm


def tensor_int_sha256(tensor: torch.Tensor) -> str:
    payload = ",".join(str(int(x)) for x in tensor.reshape(-1).tolist()).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def pad_permuted(weight: torch.Tensor, group_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, columns = weight.shape
    blocks = (columns + group_size - 1) // group_size
    padded = torch.zeros((rows, blocks * group_size), dtype=torch.float32)
    valid = torch.zeros_like(padded, dtype=torch.bool)
    padded[:, :columns] = weight.float()
    valid[:, :columns] = True
    return padded.view(rows, blocks, group_size), valid.view(rows, blocks, group_size)
