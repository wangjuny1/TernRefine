"""Loading and reload-parity checks for detached PT2 sidecar artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch

from ternrefine.adapters import set_projection_weight, target_qk
from ternrefine.method import AffineCode
from .codebook import pad_permuted


def load_detached_artifacts(sidecar_dir: Path) -> Tuple[Dict[int, Dict[str, AffineCode]], Dict[int, Dict[str, torch.Tensor]], Dict[int, Dict[str, torch.Tensor]]]:
    payload = torch.load(sidecar_dir / "ternary_state.pt", map_location="cpu", weights_only=True)
    fp_qk = torch.load(sidecar_dir / "fp_qk.pt", map_location="cpu", weights_only=True)
    qk_checkpoint = torch.load(sidecar_dir / "model" / "qk_checkpoint.pt", map_location="cpu", weights_only=True)
    if payload.get("format") != "TernRefine_PT2_TERNARY_SIDECAR_V3":
        raise RuntimeError(f"unsupported sidecar format: {payload.get('format')}")

    codes: Dict[int, Dict[str, AffineCode]] = {}
    perms: Dict[int, Dict[str, torch.Tensor]] = {}
    for row in payload["modules"].values():
        layer = int(row["layer"])
        key = str(row["key"])
        fp_original = fp_qk[layer][key]
        raw_perm = row["ssr_perm"]
        perm = raw_perm.long()
        if (not torch.equal(perm, raw_perm) or
                not torch.equal(perm.sort().values, torch.arange(fp_original.shape[1]))):
            raise RuntimeError(f"invalid SSR permutation for layer={layer} key={key}")
        if key in codes.get(layer, {}):
            raise RuntimeError(f"duplicate sidecar entry for layer={layer} key={key}")
        fp_perm = fp_original[:, perm]
        fp_padded, valid_from_fp = pad_permuted(fp_perm, int(row["group_size"]))
        valid = row["valid"].bool()
        if "receiver_signs" not in row:
            raise RuntimeError(f"sidecar missing receiver_signs for layer={layer} key={key}")
        if "codebook_identifiable" not in row:
            raise RuntimeError(f"sidecar missing codebook_identifiable for layer={layer} key={key}")
        labels = row["T"]
        if labels.shape != valid.shape or not ((labels == -1) | (labels == 0) | (labels == 1)).all():
            raise RuntimeError("invalid ternary sidecar state")
        if (labels[~valid] != 0).any() or tuple(row["original_shape"]) != tuple(fp_original.shape):
            raise RuntimeError("invalid padding or original shape")
        receiver_signs = row["receiver_signs"]
        codebook_identifiable = row["codebook_identifiable"].to(torch.bool)
        if valid.shape != valid_from_fp.shape or bool((valid != valid_from_fp).any().item()):
            raise RuntimeError(f"valid mask mismatch after detached reload layer={layer} key={key}")
        if receiver_signs.shape != valid.shape:
            raise RuntimeError(f"receiver_signs shape mismatch layer={layer} key={key}")
        if tuple(codebook_identifiable.shape) != tuple(valid.shape[:2]):
            raise RuntimeError(f"codebook_identifiable shape mismatch layer={layer} key={key}")
        signs = receiver_signs[valid & (labels == 0)]
        if not ((signs == -1) | (signs == 1)).all():
            raise RuntimeError("invalid receiver_signs in sidecar")
        for name in ("mu", "alpha"):
            if row[name].shape != (*valid.shape[:2], 1) or not torch.isfinite(row[name]).all():
                raise RuntimeError(f"invalid sidecar codebook field {name}")
        if (row["alpha"].squeeze(-1)[codebook_identifiable] <= 0).any():
            raise RuntimeError("non-positive scale in an identifiable group")
        code = AffineCode(
            mu=row["mu"].float(),
            alpha=row["alpha"].float(),
            T=row["T"].to(torch.int8),
            valid=valid,
            original_shape=tuple(int(x) for x in row["original_shape"]),
            group_size=int(row["group_size"]),
            fp_padded=fp_padded,
            receiver_signs=receiver_signs.to(torch.int8),
            codebook_identifiable=codebook_identifiable,
        )
        codes.setdefault(layer, {})[key] = code
        perms.setdefault(layer, {})[key] = perm
    return codes, perms, qk_checkpoint


def apply_ssr_codes(
    model: torch.nn.Module,
    codes: Dict[int, Dict[str, AffineCode]],
    perms: Dict[int, Dict[str, torch.Tensor]],
    states: Dict[int, Dict[str, torch.Tensor]] | None = None,
) -> None:
    for layer, layer_codes in codes.items():
        refs = target_qk(model, layer)
        for key, code in layer_codes.items():
            state = code.T if states is None else states[layer][key]
            q_perm = (code.mu + code.alpha * state.float()).view(code.original_shape[0], -1)[:, : code.original_shape[1]]
            inverse = torch.argsort(perms[layer][key])
            q_original = q_perm[:, inverse]
            set_projection_weight(refs[key], q_original)


def detached_reload_gate(
    model: torch.nn.Module,
    codes: Dict[int, Dict[str, AffineCode]],
    perms: Dict[int, Dict[str, torch.Tensor]],
    qk_checkpoint: Dict[int, Dict[str, torch.Tensor]],
) -> Dict[str, object]:
    apply_ssr_codes(model, codes, perms, None)
    rows: List[Dict[str, object]] = []
    for layer, layer_codes in codes.items():
        refs = target_qk(model, layer)
        for key, code in layer_codes.items():
            q_perm = (code.mu + code.alpha * code.T.float()).view(code.original_shape[0], -1)[:, : code.original_shape[1]]
            q_original = q_perm[:, torch.argsort(perms[layer][key])]
            saved = qk_checkpoint[layer][key].float()
            deployed = refs[key].module.weight.detach().float().cpu()
            rows.append({
                "layer": int(layer),
                "key": key,
                "sidecar_vs_saved_max_abs": float((q_original - saved).abs().max().item()),
                "deployed_vs_saved_max_abs": float((deployed - saved).abs().max().item()),
                "ssr_bijection": sorted(perms[layer][key].tolist()) == list(range(code.original_shape[1])),
            })
    max_sidecar = max(float(row["sidecar_vs_saved_max_abs"]) for row in rows)
    max_deployed = max(float(row["deployed_vs_saved_max_abs"]) for row in rows)
    return {
        "pass": len(rows) == 64 and max_sidecar < 1e-3 and max_deployed < 1e-3 and all(bool(row["ssr_bijection"]) for row in rows),
        "qk_module_count": len(rows),
        "expected_qk_module_count": 64,
        "max_sidecar_vs_saved_q_residual": max_sidecar,
        "max_deployed_vs_saved_q_residual": max_deployed,
        "module_rows": rows,
    }
