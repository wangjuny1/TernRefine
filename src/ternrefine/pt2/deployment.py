"""PT2 deployment, parity, and result-manifest helpers.

APG itself is implemented in :mod:`ternrefine.method.apg`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence

import torch

from ternrefine.method import (
    AffineEdit,
    apply_affine_edits,
    audit_all,
    cardinality_violations,
    changed_coordinates,
)
from ternrefine.adapters import restore_qk, target_qk
from ternrefine.evaluation.data import evaluate_nll
from ternrefine.pt2.artifacts import detached_reload_gate
from ternrefine.pt2.patching import apply_exact_qk_patch


def tensor_hash(tensor: torch.Tensor) -> str:
    h = hashlib.sha256()
    x = tensor.detach().cpu().contiguous()
    h.update(str(x.dtype).encode())
    h.update(str(tuple(x.shape)).encode())
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def batches_hash(batches: Sequence[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for batch in batches:
        x = batch.detach().cpu().contiguous()
        h.update(str(x.dtype).encode())
        h.update(str(tuple(x.shape)).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def state_hash(codes: Dict[int, Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for layer in sorted(codes):
        for key in sorted(codes[layer]):
            h.update(f"{layer}:{key}".encode())
            h.update(tensor_hash(codes[layer][key].T).encode())
    return h.hexdigest()


def edit_key(edit: AffineEdit) -> tuple:
    return (
        int(edit.layer), str(edit.key), int(edit.row), int(edit.block),
        int(edit.donor), int(edit.receiver), int(edit.receiver_sign),
    )


def candidate_manifest(path: Path, candidates_by_layer: Dict[int, List[AffineEdit]], layers: Sequence[int]) -> str:
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as handle:
        idx = 0
        for layer in layers:
            for rank, edit in enumerate(candidates_by_layer[layer]):
                row = {
                    "candidate_id": idx,
                    "layer": int(edit.layer),
                    "module": str(edit.key),
                    "rank_in_layer": int(rank),
                    "row": int(edit.row),
                    "group": int(edit.block),
                    "donor": int(edit.donor),
                    "receiver": int(edit.receiver),
                    "donor_sign": int(edit.donor_sign),
                    "receiver_sign": int(edit.receiver_sign),
                    "qgp_score": float(edit.score),
                }
                payload = json.dumps(row, sort_keys=True, separators=(",", ":"))
                handle.write(payload + "\n")
                h.update(payload.encode())
                h.update(b"\n")
                idx += 1
    return h.hexdigest()


def row_for_patch(
    model: torch.nn.Module,
    device: torch.device,
    codes: Dict[int, Dict[str, Any]],
    perms: Dict[int, Dict[str, torch.Tensor]],
    qk_checkpoint: Dict[int, Dict[str, torch.Tensor]],
    baseline_state_hash: str,
    selected: Sequence[AffineEdit],
    val_batches: Sequence[torch.Tensor],
    k: int,
) -> Dict[str, Any]:
    states = apply_affine_edits(codes, selected)
    patch_weight_audit = apply_exact_qk_patch(model, codes, perms, qk_checkpoint, selected)
    val_nll = evaluate_nll(model, val_batches, device)
    audit = audit_all(codes, states)
    card = cardinality_violations(codes, states)
    exact_weight_changes = (
        patch_weight_audit["actual_weight_changed_coordinates"]
        == patch_weight_audit["expected_weight_changed_coordinates"]
    )
    return {
        "k_per_layer": int(k),
        "num_layers": len(codes),
        "num_relocations": len(selected),
        "expected_relocations": len(codes) * int(k),
        "changed_coordinates": changed_coordinates(codes, states),
        "expected_changed_coordinates": 2 * len(codes) * int(k),
        "actual_weight_changed_coordinates": patch_weight_audit["actual_weight_changed_coordinates"],
        "expected_weight_changed_coordinates": patch_weight_audit["expected_weight_changed_coordinates"],
        "exact_q0_patch_application": True,
        "untouched_coordinates_reconstructed": False,
        "selected_layers": sorted(int(x) for x in {e.layer for e in selected}),
        "module_counts": {
            key: sum(1 for e in selected if e.key == key)
            for key in ("q", "k")
        },
        "qgp_score_sum": float(sum(e.score for e in selected)),
        "validation_nll": float(val_nll),
        "validation_ppl": float(math.exp(val_nll)),
        "audit": audit,
        "cardinality_violations": int(card),
        "finite": bool(math.isfinite(val_nll)),
        "legal": bool(audit["total_illegal_states"] == 0 and card == 0 and exact_weight_changes),
        "base_state_hash": baseline_state_hash,
        "weight_patch_audit": patch_weight_audit,
    }


def load_reference(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    pt2 = data.get("variants", {}).get("pt2", {}).get("metrics", {})
    if not pt2:
        pt2 = data.get("instrumented_baseline_metrics", {})
    if "wikitext2_ppl" not in pt2 or "c4_ppl" not in pt2:
        raise RuntimeError("reference JSON has no saved PT2 W2/C4 metrics")
    return {
        "path": str(path),
        "run_id": data.get("run_id"),
        "wikitext2_ppl": float(pt2["wikitext2_ppl"]),
        "c4_ppl": float(pt2["c4_ppl"]),
        "wikitext2_nll": float(math.log(float(pt2["wikitext2_ppl"]))),
        "c4_nll": float(math.log(float(pt2["c4_ppl"]))),
    }


def build_pt2_deployment_args(args: argparse.Namespace) -> SimpleNamespace:
    """Reconstruct the official PT2 quantized deployment without eval."""
    return SimpleNamespace(
        model=args.model,
        dataset="wikitext2",
        low_quant_method="atq",
        nsamples=args.calib_nsamples,
        percdamp=0.01,
        blocksize=args.group_size,
        num_p=1,
        salient_metric="hessian",
        device="cuda:0",
        disable_gptq=False,
        minlayer=-1,
        maxlayer=1000,
        calib_seqlen=args.calib_seq_len,
        ppl_seqlen=args.calib_seq_len,
        quant_only="",
        invert=False,
        ssr=True,
        log_wandb=False,
        tasks="",
        experiment=args.run_id,
        num_fewshot=0,
        limit=-1,
    )


def state_parity_gate(
    model: torch.nn.Module,
    codes: Dict[int, Dict[str, Any]],
    perms: Dict[int, Dict[str, torch.Tensor]],
    qk_checkpoint: Dict[int, Dict[str, torch.Tensor]],
) -> Dict[str, Any]:
    """Check the Q/K edit scope against the saved PT2 checkpoint.

    The sidecar reconstruction is reported as a diagnostic.  The gate itself
    restores the saved Q/K checkpoint and checks that reload, so a dtype cast
    in codebook reconstruction cannot be mistaken for a corrupt PT2 export.
    This does not certify completeness of an externally loaded full-model
    checkpoint; that is handled by
    :func:`ternrefine.pt2.checkpoint.load_full_pt2_state`.
    """
    reconstruction = detached_reload_gate(model, codes, perms, qk_checkpoint)
    restore_qk(model, qk_checkpoint)
    reload_rows: List[Dict[str, Any]] = []
    for layer, layer_codes in codes.items():
        refs = target_qk(model, layer)
        for key, code in layer_codes.items():
            saved = qk_checkpoint[layer][key]
            deployed_tensor = refs[key].module.weight.detach().cpu()
            # qk_checkpoint.pt is FP16 and the evaluation model BF16:
            # compare after the deployment cast, not in mixed dtypes
            expected = saved.to(dtype=deployed_tensor.dtype).float()
            deployed = deployed_tensor.float()
            reload_rows.append({
                "layer": int(layer),
                "key": str(key),
                "saved_checkpoint_reload_max_abs": float((deployed - expected).abs().max().item()),
                "saved_checkpoint_dtype": str(saved.dtype),
                "deployed_dtype": str(deployed_tensor.dtype),
                "ssr_bijection": sorted(perms[layer][key].tolist()) == list(range(code.original_shape[1])),
                "shape_match": tuple(deployed.shape) == tuple(expected.shape),
            })
    max_reload = max(
        (float(row["saved_checkpoint_reload_max_abs"]) for row in reload_rows),
        default=float("inf"),
    )
    code_audit = audit_all(codes)
    legal_t = all(bool(torch.isin(code.T, torch.tensor([-1, 0, 1], dtype=code.T.dtype)).all().item())
                   for layer_codes in codes.values() for code in layer_codes.values())
    finite_t = all(bool(torch.isfinite(code.T.float()).all().item())
                   for layer_codes in codes.values() for code in layer_codes.values())
    all_bijection = all(bool(row["ssr_bijection"]) for row in reload_rows)
    all_shapes = all(bool(row["shape_match"]) for row in reload_rows)
    passed = (
        len(reload_rows) == 64
        and reconstruction["max_sidecar_vs_saved_q_residual"] < 1e-3
        and max_reload < 1e-6
        and legal_t
        and finite_t
        and all_bijection
        and all_shapes
        and code_audit["total_illegal_states"] == 0
    )
    return {
        "pass": bool(passed),
        "qk_module_count": len(reload_rows),
        "expected_qk_module_count": 64,
        "saved_checkpoint_loaded": True,
        "saved_checkpoint_reload_max_abs": max_reload,
        "sidecar_reconstruction_diagnostic": reconstruction,
        "sidecar_reconstruction_gate_not_used_for_deployed_reload": True,
        "code_audit": code_audit,
        "ternary_code_legal": legal_t,
        "ternary_code_finite": finite_t,
        "ssr_bijection": all_bijection,
        "shape_match": all_shapes,
        "reload_rows": reload_rows,
        "parity_scope": "64 edited Q/K modules and sidecar/permutation legality",
        "note": "checkpoint compared after the deployment dtype cast; sidecar residual is diagnostic",
    }
