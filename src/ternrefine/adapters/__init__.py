"""Model adapters exposing frozen Q/K ternary states."""

from .affine import apply_affine_patch, make_affine_code, pad_columns
from .transformer import (
    ProjectionRef,
    architecture_name,
    get_decoder_layers,
    get_layer,
    projection_weight,
    restore_qk,
    set_projection_weight,
    snapshot_qk,
    target_modules,
    target_qk,
)

__all__ = [
    "apply_affine_patch", "make_affine_code", "pad_columns",
    "ProjectionRef", "architecture_name", "get_decoder_layers", "get_layer",
    "projection_weight", "restore_qk", "set_projection_weight", "snapshot_qk",
    "target_modules", "target_qk",
]
