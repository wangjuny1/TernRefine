"""Shared state and edit types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass(frozen=True)
class Relocation:
    """A legal donor-receiver CPSR move inside one quantization group."""

    layer: int
    module: str
    row: int
    group: int
    donor: int
    receiver: int
    donor_sign: int
    receiver_sign: int
    score: float = 0.0


@dataclass(frozen=True)
class APGPoint:
    """One validation point on an APG prefix curve."""

    patch_size: int
    validation_loss: float
    num_relocations: int
    changed_coordinates: int


@dataclass
class AffineCode:
    """Frozen affine ternary state ``Q = mu + alpha * T`` for grouped weights."""

    mu: "torch.Tensor"
    alpha: "torch.Tensor"
    T: "torch.Tensor"
    valid: "torch.Tensor"
    original_shape: Tuple[int, int]
    group_size: int
    fp_padded: "torch.Tensor"
    receiver_signs: "torch.Tensor | None" = None
    codebook_identifiable: "torch.Tensor | None" = None


@dataclass(frozen=True)
class AffineEdit:
    """One model-scale CPSR relocation with its QGP score."""

    layer: int
    key: str
    row: int
    block: int
    donor: int
    receiver: int
    donor_sign: int
    receiver_sign: int
    score: float
    score_exact: float | None = None
