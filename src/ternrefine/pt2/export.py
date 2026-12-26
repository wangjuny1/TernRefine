"""PT2 instrumentation and detached-sidecar export helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

from ternrefine.adapters import get_decoder_layers
from ternrefine.method import AffineCode, audit_all, receiver_signs_for_code
from .codebook import (
    FINAL_CODEBOOK_DECODE_TOL,
    compose_ssr_perm,
    decode_final_pt2_codebook,
    pad_permuted,
    tensor_int_sha256,
)


def module_by_name(layer: torch.nn.Module, name: str) -> torch.nn.Module:
    current = layer
    for part in name.split("."):
        current = getattr(current, part)
    return current


def module_specs(model: torch.nn.Module) -> List[Tuple[int, str, torch.nn.Module]]:
    names = [
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.q_proj",
        "self_attn.o_proj",
        "mlp.up_proj",
        "mlp.gate_proj",
        "mlp.down_proj",
    ]
    return [
        (layer_idx, name, module_by_name(layer, name))
        for layer_idx, layer in enumerate(get_decoder_layers(model))
        for name in names
    ]


class Capture:
    def __init__(self) -> None:
        self.initial_t: torch.Tensor | None = None
        self.final_t: torch.Tensor | None = None
        self.last_itf_alpha: torch.Tensor | None = None
        self.last_itf_mean: torch.Tensor | None = None
        self.records: List[Dict[str, torch.Tensor]] = []
        self.modules: List[Dict[str, object]] = []
        self.active_ssr: object | None = None
        self.local_perms: List[torch.Tensor] = []
        self.total_quantizer_calls = 0
        # full-state export needs T for every module, but dense q only for Q/K
        self.store_all_t = False

    def reset_quantizer(self) -> None:
        self.initial_t = None
        self.final_t = None
        self.last_itf_alpha = None
        self.last_itf_mean = None


def install_capture(qmod: object, gptqmod: object, ssrmod: object, capture: Capture, group_size: int):
    original_init = qmod.ternary_init
    original_update = qmod.update_ternary
    original_quantize = qmod.TernaryQuantizer.quantize
    original_regular_fasterquant = gptqmod.GPTQ.fasterquant
    original_ssr_fasterquant = ssrmod.GPTQ_SSR.fasterquant
    original_topk = ssrmod.topk_similar_columns

    def init_capture(x, *args, **kwargs):
        result = original_init(x, *args, **kwargs)
        capture.initial_t = result[2].detach().float().cpu().clone()
        return result

    def update_capture(x, alpha, mean):
        result = original_update(x, alpha, mean)
        capture.final_t = result.detach().float().cpu().clone()
        capture.last_itf_alpha = torch.as_tensor(alpha).detach().float().cpu().clone()
        capture.last_itf_mean = torch.as_tensor(mean).detach().float().cpu().clone()
        return result

    def quantize_capture(self, w, *args, **kwargs):
        capture.reset_quantizer()
        q, returned_t = original_quantize(self, w, *args, **kwargs)
        ternary = capture.final_t if capture.final_t is not None else capture.initial_t
        if ternary is None:
            raise RuntimeError("PT2 quantizer did not expose a ternary state")
        q_cpu = q.detach().float().cpu().clone()
        if capture.last_itf_alpha is None:
            raise RuntimeError("PT2 quantizer did not expose the last ITF alpha needed for degenerate-row fallback")
        # AGA can update alpha/mu after the last update_ternary call, so decode
        # the deployed codebook from the returned Q and the frozen T
        t_cpu = ternary.detach().to(torch.int8).cpu().clone()
        if q_cpu.shape != t_cpu.shape:
            raise RuntimeError(f"quantizer state shape mismatch q={q_cpu.shape} T={t_cpu.shape}")
        mean_cpu, alpha_cpu, identifiable, decode_residual = decode_final_pt2_codebook(
            q_cpu,
            t_cpu,
            fallback_alpha=capture.last_itf_alpha,
        )
        capture.records.append({
            "q": q_cpu,
            "T": t_cpu,
            "alpha": alpha_cpu,
            "mean": mean_cpu,
            "codebook_identifiable": identifiable,
            "decode_residual": decode_residual,
        })
        capture.total_quantizer_calls += 1
        return q, returned_t

    def topk_capture(w_left, *args, **kwargs):
        result = original_topk(w_left, *args, **kwargs)
        if capture.active_ssr is not None:
            capture.local_perms.append(result.detach().cpu().clone())
        return result

    def regular_capture(self, *args, **kwargs):
        # keep only this module's block captures; holding all 224 modules
        # exceeded the 128 GiB cgroup limit
        capture.records = []
        result = original_regular_fasterquant(self, *args, **kwargs)
        q_blocks = capture.records
        if not q_blocks:
            raise RuntimeError("regular PT2 module produced no quantizer records")
        module_index = len(capture.modules)
        is_target = module_index % 7 in (0, 2)
        q_cat = torch.cat([row["q"] for row in q_blocks], dim=1)
        t_cat = torch.cat([row["T"] for row in q_blocks], dim=1)
        alpha_cat = torch.cat([row["alpha"] for row in q_blocks], dim=1)
        mean_cat = torch.cat([row["mean"] for row in q_blocks], dim=1)
        identifiable_cat = torch.cat([row["codebook_identifiable"] for row in q_blocks], dim=1)
        decode_residual_cat = torch.cat([row["decode_residual"] for row in q_blocks], dim=1)
        columns = int(q_cat.shape[1])
        capture.modules.append({
            "q": q_cat if is_target else None,
            "T": t_cat if (is_target or capture.store_all_t) else None,
            "alpha": alpha_cat if is_target else None,
            "mean": mean_cat if is_target else None,
            "codebook_identifiable": identifiable_cat if is_target else None,
            "decode_residual": decode_residual_cat if is_target else None,
            "perm": torch.arange(columns, dtype=torch.long),
            "ssr": False,
            "shape": [int(q_cat.shape[0]), columns],
        })
        capture.records = []
        return result

    def ssr_capture(self, *args, **kwargs):
        capture.records = []
        capture.active_ssr = self
        capture.local_perms = []
        try:
            result = original_ssr_fasterquant(self, *args, **kwargs)
        finally:
            capture.active_ssr = None
        q_blocks = capture.records
        if not q_blocks:
            raise RuntimeError("SSR PT2 module produced no quantizer records")
        q_cat = torch.cat([row["q"] for row in q_blocks], dim=1)
        t_cat = torch.cat([row["T"] for row in q_blocks], dim=1)
        alpha_cat = torch.cat([row["alpha"] for row in q_blocks], dim=1)
        mean_cat = torch.cat([row["mean"] for row in q_blocks], dim=1)
        identifiable_cat = torch.cat([row["codebook_identifiable"] for row in q_blocks], dim=1)
        decode_residual_cat = torch.cat([row["decode_residual"] for row in q_blocks], dim=1)
        blocksize = int(kwargs.get("blocksize", group_size))
        perm = compose_ssr_perm(int(q_cat.shape[1]), blocksize, capture.local_perms)
        module_index = len(capture.modules)
        is_target = module_index % 7 in (0, 2)
        capture.modules.append({
            "q": q_cat if is_target else None,
            "T": t_cat if (is_target or capture.store_all_t) else None,
            "alpha": alpha_cat if is_target else None,
            "mean": mean_cat if is_target else None,
            "codebook_identifiable": identifiable_cat if is_target else None,
            "decode_residual": decode_residual_cat if is_target else None,
            "perm": perm,
            "ssr": True,
            "shape": [int(q_cat.shape[0]), int(q_cat.shape[1])],
        })
        capture.records = []
        return result

    qmod.ternary_init = init_capture
    qmod.update_ternary = update_capture
    qmod.TernaryQuantizer.quantize = quantize_capture
    gptqmod.GPTQ.fasterquant = regular_capture
    ssrmod.GPTQ_SSR.fasterquant = ssr_capture
    ssrmod.topk_similar_columns = topk_capture

    def restore() -> None:
        qmod.ternary_init = original_init
        qmod.update_ternary = original_update
        qmod.TernaryQuantizer.quantize = original_quantize
        gptqmod.GPTQ.fasterquant = original_regular_fasterquant
        ssrmod.GPTQ_SSR.fasterquant = original_ssr_fasterquant
        ssrmod.topk_similar_columns = original_topk

    return restore


def build_codes(
    model: torch.nn.Module,
    fp_qk: Dict[int, Dict[str, torch.Tensor]],
    captured_modules: Sequence[Dict[str, object]],
    group_size: int,
) -> Tuple[Dict[int, Dict[str, AffineCode]], Dict[int, Dict[str, torch.Tensor]], Dict[str, object]]:
    specs = module_specs(model)
    if len(specs) != len(captured_modules):
        raise RuntimeError(f"module capture mismatch specs={len(specs)} captures={len(captured_modules)}")
    codes: Dict[int, Dict[str, AffineCode]] = {}
    perms: Dict[int, Dict[str, torch.Tensor]] = {}
    parity_rows: List[Dict[str, object]] = []
    for (_, (layer, name, module)) in enumerate(specs):
        capture = captured_modules[_]
        if name not in {"self_attn.q_proj", "self_attn.k_proj"}:
            continue
        key = "q" if name.endswith("q_proj") else "k"
        q_perm = capture["q"].float()
        t_perm = capture["T"].float()
        alpha_pt2 = capture.get("alpha")
        mean_pt2 = capture.get("mean")
        identifiable_pt2 = capture.get("codebook_identifiable")
        decode_residual_pt2 = capture.get("decode_residual")
        if alpha_pt2 is None or mean_pt2 is None or identifiable_pt2 is None or decode_residual_pt2 is None:
            raise RuntimeError(f"missing final PT2 codebook metadata layer={layer} name={name}")
        perm = capture["perm"].long()
        if q_perm.shape != t_perm.shape or q_perm.shape[1] != module.weight.shape[1]:
            raise RuntimeError(f"capture shape mismatch layer={layer} name={name} capture={q_perm.shape} module={module.weight.shape}")
        fp_original = fp_qk[layer][key]
        fp_perm = fp_original[:, perm]
        fp_padded, valid = pad_permuted(fp_perm, group_size)
        rows, columns = q_perm.shape
        blocks = (columns + group_size - 1) // group_size
        t_padded = torch.zeros((rows, blocks * group_size), dtype=torch.float32)
        q_padded = torch.zeros_like(t_padded)
        t_padded[:, :columns] = t_perm
        q_padded[:, :columns] = q_perm
        t_group = t_padded.view(rows, blocks, group_size).round().to(torch.int8)
        q_group = q_padded.view(rows, blocks, group_size)
        if (
            tuple(alpha_pt2.shape) != (rows, blocks)
            or tuple(mean_pt2.shape) != (rows, blocks)
            or tuple(identifiable_pt2.shape) != (rows, blocks)
            or tuple(decode_residual_pt2.shape) != (rows, blocks)
        ):
            raise RuntimeError(
                f"PT2 codebook metadata shape mismatch layer={layer} name={name} "
                f"alpha={tuple(alpha_pt2.shape)} mean={tuple(mean_pt2.shape)} "
                f"identifiable={tuple(identifiable_pt2.shape)} residual={tuple(decode_residual_pt2.shape)} "
                f"expected={(rows, blocks)}"
            )
        identifiable = identifiable_pt2.to(torch.bool)
        mu = mean_pt2.float().unsqueeze(-1)
        alpha = alpha_pt2.float().unsqueeze(-1)
        if bool((identifiable & (alpha.squeeze(-1) <= 0)).any().item()):
            raise RuntimeError(f"final PT2 codebook has non-positive alpha in CPSR-identifiable groups layer={layer} name={name}")
        residuals: List[float] = []
        for block in range(blocks):
            width = min(group_size, columns - block * group_size)
            residual = float(
                (
                    q_group[:, block, :width]
                    - (mu[:, block, :] + alpha[:, block, :] * t_group[:, block, :width].float())
                ).abs().max().item()
            )
            residuals.append(residual)
        code = AffineCode(
            mu=mu,
            alpha=alpha,
            T=t_group,
            valid=valid,
            original_shape=(int(rows), int(columns)),
            group_size=group_size,
            fp_padded=fp_padded,
            receiver_signs=torch.where((fp_padded - mu) >= 0, 1, -1).to(torch.int8),
            codebook_identifiable=identifiable,
        )
        codes.setdefault(layer, {})[key] = code
        perms.setdefault(layer, {})[key] = perm
        inverse = torch.argsort(perm)
        q_original = q_perm[:, inverse]
        deployed = module.weight.detach().float().cpu()
        captured_q = q_original.to(deployed.dtype).float()
        parity_rows.append({
            "layer": layer,
            "module": name,
            "shape": [int(rows), int(columns)],
            "groups": blocks,
            "ssr": bool(capture["ssr"]),
            "permutation_bijection": sorted(perm.tolist()) == list(range(columns)),
            "capture_codebook_residual": max(residuals),
            "final_qt_decode_residual": float(decode_residual_pt2.max().item()),
            "codebook_identifiable_groups": int(identifiable.sum().item()),
            "codebook_total_groups": int(identifiable.numel()),
            "illegal_T": int(((t_group != -1) & (t_group != 0) & (t_group != 1)).sum().item()),
            "nonfinite_T": int((~torch.isfinite(t_group.float())).sum().item()),
            "final_vs_capture_q_max_abs": float((deployed - captured_q).abs().max().item()),
            "capture_q_abs_max": float(q_original.abs().max().item()),
            "permutation_sha256": tensor_int_sha256(perm),
        })
    return codes, perms, {"rows": parity_rows}


def save_detached_artifacts(
    out_dir: Path,
    args: object,
    codes: Dict[int, Dict[str, AffineCode]],
    perms: Dict[int, Dict[str, torch.Tensor]],
    fp_qk: Dict[int, Dict[str, torch.Tensor]],
    pt2_qk: Dict[int, Dict[str, torch.Tensor]],
    parity: Dict[str, object],
) -> Dict[str, object]:
    sidecar_dir = out_dir / args.sidecar_dir_name
    model_dir = sidecar_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    ternary_payload: Dict[str, object] = {
        "format": "TernRefine_PT2_TERNARY_SIDECAR_V3",
        "modules": {},
    }
    for layer, layer_codes in codes.items():
        for key, code in layer_codes.items():
            module_id = f"{layer}.{key}"
            ternary_payload["modules"][module_id] = {
                "layer": int(layer),
                "key": key,
                "T": code.T.cpu().contiguous(),
                "mu": code.mu.cpu().contiguous(),
                "alpha": code.alpha.cpu().contiguous(),
                "valid": code.valid.cpu().contiguous(),
                "receiver_signs": receiver_signs_for_code(code).cpu().contiguous(),
                "codebook_identifiable": (
                    code.codebook_identifiable.cpu().contiguous()
                    if code.codebook_identifiable is not None
                    else torch.ones(code.T.shape[:2], dtype=torch.bool)
                ),
                "original_shape": tuple(int(x) for x in code.original_shape),
                "group_size": int(code.group_size),
                "ssr_perm": perms[layer][key].cpu().contiguous(),
            }

    torch.save(ternary_payload, sidecar_dir / "ternary_state.pt")
    torch.save(fp_qk, sidecar_dir / "fp_qk.pt")
    torch.save(pt2_qk, model_dir / "qk_checkpoint.pt")

    metadata = {
        "format": "TernRefine_PT2_METADATA_V3",
        "experiment": "detached PT2 plug-in interface",
        "run_id": args.run_id,
        "pt2_root": args.pt2_root,
        "model": args.model,
        "config": vars(args),
        "artifacts": {
            "ternary_state": str(sidecar_dir / "ternary_state.pt"),
            "fp_qk": str(sidecar_dir / "fp_qk.pt"),
            "qk_checkpoint": str(model_dir / "qk_checkpoint.pt"),
        },
        "codebook_metadata": {
            "mu_alpha_source": "exact_decode_from_final_pt2_q_and_T",
            "mu_alpha_refit": False,
            "final_qt_decode_tolerance": FINAL_CODEBOOK_DECODE_TOL,
            "single_state_groups": "excluded_from_CPSR_as_non_identifiable",
            "last_itf_alpha_usage": "fallback_scale_only_for_non_identifiable_single_state_groups",
            "receiver_signs_frozen_in_sidecar": True,
        },
        "state_parity_at_export": {
            "pass": bool(parity["pass"]),
            "qk_module_count": int(parity["qk_module_count"]),
            "max_capture_codebook_residual": float(parity["max_capture_codebook_residual"]),
            "max_final_qt_decode_residual": float(parity["max_final_qt_decode_residual"]),
            "max_final_vs_capture_q_residual": float(parity["max_final_vs_capture_q_residual"]),
        },
    }
    (sidecar_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    return metadata


def parity_gate(
    codes: Dict[int, Dict[str, AffineCode]],
    parity_detail: Dict[str, object],
    perms: Dict[int, Dict[str, torch.Tensor]],
    group_size: int,
) -> Dict[str, object]:
    rows = parity_detail["rows"]
    code_audit = audit_all(codes)
    max_capture_residual = max((float(row["capture_codebook_residual"]) for row in rows), default=float("inf"))
    max_decode_residual = max((float(row["final_qt_decode_residual"]) for row in rows), default=float("inf"))
    max_deployed_residual = max((float(row["final_vs_capture_q_max_abs"]) for row in rows), default=float("inf"))
    illegal = sum(int(row["illegal_T"]) for row in rows)
    nonfinite = sum(int(row["nonfinite_T"]) for row in rows)
    all_bijection = all(bool(row["permutation_bijection"]) for row in rows)
    passed = (
        len(rows) == 64
        and group_size == 128
        and illegal == 0
        and nonfinite == 0
        and all_bijection
        and max_capture_residual <= FINAL_CODEBOOK_DECODE_TOL
        and max_decode_residual <= FINAL_CODEBOOK_DECODE_TOL
        and max_deployed_residual < 1e-3
        and code_audit["total_illegal_states"] == 0
        and all(len(perms[layer]) == 2 for layer in perms)
    )
    return {
        "pass": passed,
        "qk_module_count": len(rows),
        "expected_qk_module_count": 64,
        "group_size": group_size,
        "scale_granularity": "per-row per-SSR-group",
        "ssr_permutation_recorded": all(bool(row["ssr"]) for row in rows),
        "permutation_bijection": all_bijection,
        "illegal_T_count": illegal,
        "nonfinite_T_count": nonfinite,
        "max_capture_codebook_residual": max_capture_residual,
        "max_final_qt_decode_residual": max_decode_residual,
        "max_final_vs_capture_q_residual": max_deployed_residual,
        "code_audit": code_audit,
        "module_rows": rows,
    }
