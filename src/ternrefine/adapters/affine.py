"""Ordinary affine ternary-state construction and model application adapters."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch

from ternrefine.method import AffineCode, affine_weight
from .transformer import set_projection_weight, target_qk


def pad_columns(weight: torch.Tensor, group_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if weight.ndim != 2:
        raise ValueError(f"expected a 2-D weight matrix, got shape={tuple(weight.shape)}")
    rows, cols = weight.shape
    blocks = (cols + group_size - 1) // group_size
    padded_cols = blocks * group_size
    padded = torch.zeros((rows, padded_cols), dtype=torch.float32)
    padded[:, :cols] = weight.detach().float().cpu()
    valid = torch.zeros((rows, padded_cols), dtype=torch.bool)
    valid[:, :cols] = True
    return padded.view(rows, blocks, group_size), valid.view(rows, blocks, group_size)


def make_affine_code(weight: torch.Tensor, group_size: int, threshold_factor: float) -> AffineCode:
    """Build the frozen ordinary-affine ternary initializer for one weight."""

    padded, valid = pad_columns(weight, group_size)
    if not math.isfinite(threshold_factor) or threshold_factor < 0 or not torch.isfinite(padded).all():
        raise ValueError("expected finite weights and a finite nonnegative threshold factor")
    count = valid.sum(dim=-1, keepdim=True).clamp_min(1).float()
    mu = (padded * valid.float()).sum(dim=-1, keepdim=True) / count
    centered = (padded - mu) * valid.float()
    threshold = float(threshold_factor) * centered.abs().sum(dim=-1, keepdim=True) / count
    T = torch.zeros_like(padded, dtype=torch.int8)
    T[(centered > threshold) & valid] = 1
    T[(centered < -threshold) & valid] = -1
    active = T.abs().float()
    denom = active.sum(dim=-1, keepdim=True)
    alpha_raw = (centered * T.float()).sum(dim=-1, keepdim=True)
    alpha = torch.where(denom > 0, alpha_raw / denom.clamp_min(1.0), torch.zeros_like(alpha_raw))
    receiver_signs = torch.where(centered >= 0, 1, -1).to(torch.int8)
    identifiable = (active.sum(dim=-1) > 0) & (((T == 0) & valid).sum(dim=-1) > 0) & (alpha.squeeze(-1) > 0)
    return AffineCode(
        mu=mu,
        alpha=alpha,
        T=T,
        valid=valid,
        original_shape=tuple(weight.shape),
        group_size=int(group_size),
        fp_padded=padded,
        receiver_signs=receiver_signs,
        codebook_identifiable=identifiable,
    )


def apply_affine_patch(model: torch.nn.Module, codes: Dict[int, Dict[str, AffineCode]], states=None) -> None:
    """Write a baseline or refined affine ternary state into model Q/K weights."""

    for layer, layer_codes in codes.items():
        refs = target_qk(model, int(layer))
        for key, code in layer_codes.items():
            state = None if states is None else states[layer][key]
            set_projection_weight(refs[key], affine_weight(code, state))
