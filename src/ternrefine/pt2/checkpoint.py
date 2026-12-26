"""Frozen PT2 deployment loading for the Llama-2-7B example.

Restores a previously exported PT2 full-state checkpoint into an already
constructed model, so TernRefine can reuse one frozen initializer without
re-running PT2.  A file loaded here must contain all seven decoder projections
per layer, so a partial snapshot cannot pass as a full state.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import torch

from ternrefine.adapters import get_decoder_layers


# the seven decoder projections the PT2 exporter instruments per Llama layer,
# in decoder-local namespace
PT2_DECODER_MODULE_NAMES: Tuple[str, ...] = (
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.q_proj",
    "self_attn.o_proj",
    "mlp.up_proj",
    "mlp.gate_proj",
    "mlp.down_proj",
)

PT2_MODULE_ENCODINGS: Tuple[str, ...] = ("ternary", "raw_weight")


def _module_by_name(layer: torch.nn.Module, name: str) -> torch.nn.Module:
    current = layer
    for part in name.split("."):
        current = getattr(current, part)
    return current


def _tensor_sha256(tensor: torch.Tensor) -> str:
    """Hash exact tensor bytes together with dtype/shape metadata."""
    x = tensor.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(x.dtype).encode("utf-8"))
    h.update(str(tuple(int(v) for v in x.shape)).encode("utf-8"))
    # view(uint8) also works for BF16 tensors, for which numpy conversion of the
    # original dtype is not universally supported.
    h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _expected_modules(model: torch.nn.Module) -> Dict[Tuple[int, str], torch.nn.Module]:
    layers = get_decoder_layers(model)
    expected: Dict[Tuple[int, str], torch.nn.Module] = {}
    for layer_idx, layer in enumerate(layers):
        for name in PT2_DECODER_MODULE_NAMES:
            try:
                module = _module_by_name(layer, name)
            except AttributeError as exc:
                raise RuntimeError(
                    f"model is missing PT2 decoder module layer={layer_idx} name={name}"
                ) from exc
            if not hasattr(module, "weight") or module.weight.ndim != 2:
                raise RuntimeError(
                    f"PT2 decoder target is not a 2-D weight module: layer={layer_idx} name={name}"
                )
            expected[(layer_idx, name)] = module
    return expected


def _validate_perm(perm: torch.Tensor, columns: int, *, layer: int, name: str) -> torch.Tensor:
    perm = perm.long().reshape(-1)
    if perm.numel() != columns:
        raise RuntimeError(
            f"PT2 permutation length mismatch layer={layer} name={name}: "
            f"got={perm.numel()} expected={columns}"
        )
    if sorted(int(x) for x in perm.tolist()) != list(range(columns)):
        raise RuntimeError(f"PT2 permutation is not a bijection layer={layer} name={name}")
    return perm


def _row_encoding(row: Dict[str, Any], fmt: str) -> str:
    """Resolve a module encoding; V1 rows may omit it and are ternary."""
    encoding = row.get("encoding")
    if encoding is None and fmt == "TernRefine_PT2_FULL_STATE_V1":
        return "ternary"
    if encoding not in PT2_MODULE_ENCODINGS:
        raise RuntimeError(f"unsupported PT2 module encoding: {encoding!r}")
    return str(encoding)


def _count_encodings(rows: Iterable[Dict[str, Any]], fmt: str) -> Tuple[int, int]:
    raw = 0
    ternary = 0
    for row in rows:
        encoding = _row_encoding(row, fmt)
        if encoding == "raw_weight":
            raw += 1
        else:
            ternary += 1
    return ternary, raw


def load_full_pt2_state(model: torch.nn.Module, checkpoint: Path) -> Dict[str, Any]:
    """Load and validate a TernRefine-exported PT2 full-state checkpoint.

    V1 stores every decoder module as ternary state plus codebook/permutation
    metadata.  V2_MIXED stores the same complete module set, with each module
    encoded either as ternary state or as an exact raw deployed weight.  The
    expected module set comes from the model structure, not from the
    checkpoint's own ``module_count`` metadata.
    """

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    fmt = payload.get("format")
    if fmt not in {"TernRefine_PT2_FULL_STATE_V1", "TernRefine_PT2_FULL_STATE_V2_MIXED"}:
        raise RuntimeError(f"unsupported PT2 checkpoint format: {fmt}")

    modules = payload.get("modules")
    if not isinstance(modules, dict):
        raise RuntimeError("PT2 full-state checkpoint is missing a modules mapping")

    expected = _expected_modules(model)
    expected_keys = set(expected)
    rows_by_key: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for storage_key, row in modules.items():
        if not isinstance(row, dict):
            raise RuntimeError(f"invalid PT2 module row at storage key {storage_key!r}")
        if "layer" not in row or "name" not in row:
            raise RuntimeError(f"PT2 module row lacks layer/name at storage key {storage_key!r}")
        key = (int(row["layer"]), str(row["name"]))
        if key in rows_by_key:
            raise RuntimeError(f"duplicate PT2 module entry layer={key[0]} name={key[1]}")
        rows_by_key[key] = row

    actual_keys = set(rows_by_key)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    if missing or unexpected:
        raise RuntimeError(
            "incomplete PT2 full-state checkpoint: "
            f"expected={len(expected_keys)} actual={len(actual_keys)} "
            f"missing={missing[:8]} unexpected={unexpected[:8]}"
        )

    declared_count = int(payload.get("module_count", -1))
    if declared_count != len(rows_by_key):
        raise RuntimeError(
            f"PT2 module_count metadata mismatch: declared={declared_count} actual={len(rows_by_key)}"
        )

    actual_ternary, actual_raw = _count_encodings(rows_by_key.values(), fmt)
    declared_ternary = int(payload.get("ternary_module_count", declared_count if fmt.endswith("V1") else -1))
    declared_raw = int(payload.get("raw_module_count", 0 if fmt.endswith("V1") else -1))
    if declared_ternary != actual_ternary or declared_raw != actual_raw:
        raise RuntimeError(
            "PT2 encoding-count metadata mismatch: "
            f"declared ternary/raw={declared_ternary}/{declared_raw} "
            f"actual={actual_ternary}/{actual_raw}"
        )
    if fmt == "TernRefine_PT2_FULL_STATE_V1" and actual_raw != 0:
        raise RuntimeError("PT2 FULL_STATE_V1 must not contain raw_weight rows")

    module_hashes: Dict[str, str] = {}
    combined = hashlib.sha256()

    # architecture order keeps the combined fingerprint independent of dict order
    for (layer_idx, name) in sorted(expected_keys):
        row = rows_by_key[(layer_idx, name)]
        module = expected[(layer_idx, name)]
        expected_shape = tuple(int(x) for x in module.weight.shape)

        encoding = _row_encoding(row, fmt)

        if encoding == "raw_weight":
            if "weight" not in row:
                raise RuntimeError(f"raw PT2 row is missing weight layer={layer_idx} name={name}")
            q_original = row["weight"].detach().cpu()
            if tuple(int(x) for x in q_original.shape) != expected_shape:
                raise RuntimeError(
                    f"raw PT2 weight shape mismatch layer={layer_idx} name={name}: "
                    f"got={tuple(q_original.shape)} expected={expected_shape}"
                )
        else:
            required = ("T", "mu", "alpha", "perm", "original_shape")
            absent = [field for field in required if field not in row]
            if absent:
                raise RuntimeError(
                    f"ternary PT2 row missing {absent} layer={layer_idx} name={name}"
                )
            original_shape = tuple(int(x) for x in row["original_shape"])
            if original_shape != expected_shape:
                raise RuntimeError(
                    f"ternary PT2 original_shape mismatch layer={layer_idx} name={name}: "
                    f"got={original_shape} expected={expected_shape}"
                )
            ternary = row["T"].to(torch.float32)
            legal_t = torch.isin(row["T"], torch.tensor([-1, 0, 1], dtype=row["T"].dtype))
            if not bool(legal_t.all().item()):
                raise RuntimeError(f"illegal ternary state in full PT2 checkpoint layer={layer_idx} name={name}")
            if not bool(torch.isfinite(ternary).all().item()):
                raise RuntimeError(f"non-finite ternary state layer={layer_idx} name={name}")
            mu = row["mu"].float()
            alpha = row["alpha"].float()
            if not bool(torch.isfinite(mu).all().item()) or not bool(torch.isfinite(alpha).all().item()):
                raise RuntimeError(f"non-finite PT2 codebook layer={layer_idx} name={name}")
            if not bool((alpha > 0).all().item()):
                raise RuntimeError(
                    f"non-positive PT2 alpha layer={layer_idx} name={name}: "
                    f"min_alpha={float(alpha.min().item())}"
                )
            q_perm = (mu + alpha * ternary).view(original_shape[0], -1)
            if q_perm.shape[1] < original_shape[1]:
                raise RuntimeError(
                    f"PT2 reconstructed width too small layer={layer_idx} name={name}: "
                    f"got={q_perm.shape[1]} expected>={original_shape[1]}"
                )
            q_perm = q_perm[:, : original_shape[1]]
            perm = _validate_perm(row["perm"], original_shape[1], layer=layer_idx, name=name)
            inverse = torch.argsort(perm)
            q_original = q_perm[:, inverse]

        if not bool(torch.isfinite(q_original.float()).all().item()):
            raise RuntimeError(f"non-finite deployed PT2 weight layer={layer_idx} name={name}")

        # Hash the exact dtype that will be deployed, then write it.
        deployed_cpu = q_original.to(dtype=module.weight.dtype, device="cpu").contiguous()
        digest = _tensor_sha256(deployed_cpu)
        canonical_name = f"{layer_idx}.{name}"
        module_hashes[canonical_name] = digest
        combined.update(canonical_name.encode("utf-8"))
        combined.update(digest.encode("ascii"))
        module.weight.data.copy_(deployed_cpu.to(device=module.weight.device))

    return {
        "format": fmt,
        "module_count": len(rows_by_key),
        "expected_module_count": len(expected_keys),
        "ternary_module_count": actual_ternary,
        "raw_module_count": actual_raw,
        "decoder_layer_count": len(get_decoder_layers(model)),
        "modules_per_decoder_layer": len(PT2_DECODER_MODULE_NAMES),
        "full_state_complete": True,
        "missing_modules": [],
        "unexpected_modules": [],
        "full_state_sha256": combined.hexdigest(),
        "module_hashes": module_hashes,
        "checkpoint": str(checkpoint),
    }
