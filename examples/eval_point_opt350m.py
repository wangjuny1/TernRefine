#!/usr/bin/env python3
"""Evaluation-point control: quantized-point vs FP-point task gradients.

One ordinary affine ternary Q0 and one shared legal CPSR candidate pool per
fitting offset; four rankings are compared on that same pool: quantized-point
CE gradient (QGP), pre-quantization FP-point CE gradient, FP-weight
reconstruction score, and deterministic random score. Each offset is
checkpointed, so the run can resume.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import time
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch

from ternrefine.evaluation.gradients import collect_ce_qk_grads
from ternrefine.evaluation.controls import (
    LAYERS,
    changed_coordinates,
    edit_id,
    finite_metrics,
    metric_delta,
    reconstruction_score,
    select_layer_balanced_compatible,
    select_unique_compatible,
)
from ternrefine.method import (
    AffineCode,
    AffineEdit,
    apply_affine_edits as apply_edits,
    audit_all,
    cardinality_violations,
    groupwise_qgp_candidates,
    score_existing_affine_edit,
)
from ternrefine.adapters import apply_affine_patch, make_affine_code, snapshot_qk
from ternrefine.evaluation.data import (
    build_c4_cached_batches,
    build_wikitext_splits,
    eval_metrics,
    evaluate_nll,
    log,
    parse_csv_ints,
    with_ppl,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/opt-350m")
    p.add_argument(
        "--revision",
        default=None,
        help="Optional Hugging Face model/tokenizer revision; recorded in result JSON.",
    )
    p.add_argument("--run-id", required=True)
    p.add_argument("--out-dir", default="results/eval_point_opt350m")
    p.add_argument("--layers", default=",".join(str(x) for x in LAYERS))
    p.add_argument("--offsets", default="0,1024,2048,3072,4096")
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--fit-batches", type=int, default=8)
    p.add_argument("--val-batches", type=int, default=8)
    p.add_argument("--w2-batches", type=int, default=8)
    p.add_argument("--c4-batches", type=int, default=8)
    p.add_argument("--val-token-offset", type=int, default=0)
    p.add_argument("--c4-token-offset", type=int, default=0)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--threshold-factor", type=float, default=0.75)
    p.add_argument("--edits-total", type=int, default=384)
    p.add_argument(
        "--allocation",
        choices=["layer_balanced", "global_allocation"],
        default="layer_balanced",
        help="16-per-layer allocation (default), or the Appendix global-allocation control.",
    )
    p.add_argument("--layer-balanced-k", type=int, default=16)
    p.add_argument("--single-sample", type=int, default=512)
    p.add_argument("--grad-batches", type=int, default=1)
    p.add_argument("--eval-pack-factor", type=int, default=1)
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--seed", type=int, default=20260910)
    return p.parse_args()


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def runtime_manifest(args: argparse.Namespace) -> Dict[str, object]:
    return {
        "model": args.model,
        "model_revision": args.revision,
        "tokenizer": args.model,
        "tokenizer_revision": args.revision,
        "seed": int(args.seed),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0),
            "gpu_count": int(torch.cuda.device_count()),
            "numpy": np.__version__,
            "transformers": _package_version("transformers"),
            "datasets": _package_version("datasets"),
        },
    }


def ranks(x: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(x), dtype=np.float64)
    # Equal scores (common for low-precision weights) receive their mean rank.
    _, inverse, counts = np.unique(arr, return_inverse=True, return_counts=True)
    midpoints = counts.cumsum() - (counts + 1) / 2.0
    return midpoints[inverse]


def spearman(x: Iterable[float], y: Iterable[float]) -> float | None:
    x_arr = np.asarray(list(x), dtype=np.float64)
    y_arr = np.asarray(list(y), dtype=np.float64)
    if x_arr.size < 3 or np.std(x_arr) == 0.0 or np.std(y_arr) == 0.0:
        return None
    return float(np.corrcoef(ranks(x_arr), ranks(y_arr))[0, 1])


def edit_with_score(edit: AffineEdit, score: float) -> AffineEdit:
    return replace(edit, score=float(score), score_exact=float(score))


def unique_candidates(candidates: Sequence[AffineEdit]) -> List[AffineEdit]:
    seen = set()
    out: List[AffineEdit] = []
    for edit in candidates:
        ident = edit_id(edit)
        if ident in seen:
            continue
        seen.add(ident)
        out.append(edit)
    return out


def per_layer_counts(edits: Sequence[AffineEdit]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for edit in edits:
        counts[str(edit.layer)] = counts.get(str(edit.layer), 0) + 1
    return counts


def stratified_sample(rows: List[Dict[str, object]], n: int, seed: int) -> List[Dict[str, object]]:
    if len(rows) <= n:
        return list(rows)
    rng = random.Random(seed)
    sorted_rows = sorted(rows, key=lambda r: float(r["q_score"]))
    buckets = np.array_split(np.arange(len(sorted_rows)), 10)
    per_bucket = max(1, n // len(buckets))
    chosen = []
    for bucket in buckets:
        idxs = bucket.tolist()
        rng.shuffle(idxs)
        chosen.extend(sorted_rows[i] for i in idxs[:per_bucket])
    if len(chosen) < n:
        remaining_ids = {id(r) for r in chosen}
        rest = [r for r in rows if id(r) not in remaining_ids]
        rng.shuffle(rest)
        chosen.extend(rest[: n - len(chosen)])
    return chosen[:n]


def pack_batches(batches: Sequence[torch.Tensor], factor: int) -> List[torch.Tensor]:
    if factor <= 1:
        return list(batches)
    packed: List[torch.Tensor] = []
    for i in range(0, len(batches), factor):
        packed.append(torch.cat(list(batches[i : i + factor]), dim=0).contiguous())
    return packed


def top_stats(rows: List[Dict[str, object]], score_key: str, delta_key: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    ranked = sorted(rows, key=lambda r: -float(r[score_key]))
    for frac in (0.01, 0.05, 0.10, 0.20):
        k = max(1, int(round(len(ranked) * frac)))
        top = ranked[:k]
        out[f"precision_at_top_{int(frac * 100)}pct"] = float(np.mean([float(r[delta_key]) < 0.0 for r in top]))
        out[f"mean_gain_at_top_{int(frac * 100)}pct"] = float(np.mean([-float(r[delta_key]) for r in top]))
    return out


def evaluate_one_edit(
    model: torch.nn.Module,
    codes: Dict[int, Dict[str, AffineCode]],
    edit: AffineEdit,
    fit: Sequence[torch.Tensor],
    val: Sequence[torch.Tensor],
    w2: Sequence[torch.Tensor],
    c4: Sequence[torch.Tensor],
    device: torch.device,
    baseline_fit: float,
    baseline_metrics: Dict[str, float],
) -> Dict[str, float]:
    states = apply_edits(codes, [edit])
    apply_affine_patch(model, codes, states)
    fit_nll = evaluate_nll(model, fit, device)
    metrics = eval_metrics(model, device, val, w2, c4)
    apply_affine_patch(model, codes)
    return {
        "fit_delta_nll": float(fit_nll - baseline_fit),
        "val_delta_nll": float(metrics["val"] - baseline_metrics["val"]),
        "w2_delta_nll": float(metrics["wikitext2_untouched"] - baseline_metrics["wikitext2_untouched"]),
        "c4_delta_nll": float(metrics["c4_untouched"] - baseline_metrics["c4_untouched"]),
    }


def evaluate_patch(
    model: torch.nn.Module,
    codes: Dict[int, Dict[str, AffineCode]],
    edits: Sequence[AffineEdit],
    val: Sequence[torch.Tensor],
    w2: Sequence[torch.Tensor],
    c4: Sequence[torch.Tensor],
    device: torch.device,
    baseline_metrics: Dict[str, float],
) -> Dict[str, object]:
    states = apply_edits(codes, edits)
    apply_affine_patch(model, codes, states)
    metrics = eval_metrics(model, device, val, w2, c4)
    audit = audit_all(codes, states)
    apply_affine_patch(model, codes)
    return {
        "num_edits": len(edits),
        "changed_coordinates": changed_coordinates(codes, states),
        "edits_per_layer": per_layer_counts(edits),
        "metrics": with_ppl(metrics),
        "delta_vs_affine_nll": metric_delta(metrics, baseline_metrics),
        "audit": audit,
        "cardinality_violations": cardinality_violations(codes, states),
        "finite": finite_metrics(metrics),
        "selected_edit_ids": [edit_id(e) for e in edits],
    }


def main() -> None:
    args = parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    started = time.time()
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if not torch.cuda.is_available():
        raise RuntimeError("OPT evaluation-point control requires CUDA")
    layers = parse_csv_ints(args.layers)
    offsets = parse_csv_ints(args.offsets)
    if not offsets or min(offsets) < 0 or len(set(offsets)) != len(offsets):
        raise ValueError("expected distinct, nonnegative fit offsets")
    if min(args.single_sample, args.eval_pack_factor, args.w2_batches, args.c4_batches, args.val_batches) <= 0:
        raise ValueError("sample count, pack factor and evaluation sizes must be positive")
    if layers != LAYERS:
        raise ValueError("OPT-350M evaluation-point protocol expects all 24 layers")
    if args.edits_total != 384 or args.group_size != 128:
        raise ValueError("OPT-350M evaluation-point protocol expects 384 relocations and group size 128")
    if args.allocation == "layer_balanced" and args.edits_total != len(layers) * args.layer_balanced_k:
        raise ValueError("layer-balanced OPT allocation requires edits_total = layers * layer_balanced_k")

    out = Path(args.out_dir) / args.run_id
    from ternrefine.evaluation.runs import prepare_run
    prepare_run(out, vars(args))
    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    reproducibility = runtime_manifest(args)
    log(f"evaluation-point: loading tokenizer/model={args.model} dtype={args.dtype} offsets={offsets}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    split_summaries = []
    for split_idx, fit_offset in enumerate(offsets):
        split_dir = out / f"offset_{fit_offset}"
        split_dir.mkdir(parents=True, exist_ok=True)
        split_result_path = split_dir / "split_result.json"
        if split_result_path.exists():
            cached = json.loads(split_result_path.read_text())
            if cached.get("status") != "complete" or cached.get("fit_offset") != fit_offset:
                raise RuntimeError("incomplete or mismatched split result")
            cached.pop("candidate_rows_sampled", None)
            split_summaries.append(cached)
            log(f"evaluation-point: resume skip completed offset={fit_offset}")
            continue

        t0 = time.time()
        log(f"evaluation-point: offset={fit_offset} start")
        fit, val, w2, wikitext_source = build_wikitext_splits(
            tokenizer,
            args.seq_len,
            args.batch_size,
            args.fit_batches,
            args.val_batches,
            args.w2_batches,
            fit_offset,
            args.val_token_offset,
            allow_synthetic_fallback=False,
        )
        c4 = build_c4_cached_batches(tokenizer, args.seq_len, args.batch_size, args.c4_batches, args.c4_token_offset)
        fit_eval = pack_batches(fit, args.eval_pack_factor)
        val_eval = pack_batches(val, args.eval_pack_factor)
        w2_eval = pack_batches(w2, args.eval_pack_factor)
        c4_eval = pack_batches(c4, args.eval_pack_factor)
        log(
            f"evaluation-point: offset={fit_offset} data ready source={wikitext_source} "
            f"c4_batches={len(c4)} eval_pack_factor={args.eval_pack_factor} "
            f"packed_fit/val/w2/c4={len(fit_eval)}/{len(val_eval)}/{len(w2_eval)}/{len(c4_eval)}"
        )

        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            revision=args.revision,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)
        model.config.use_cache = False
        model.eval()
        log(f"evaluation-point: offset={fit_offset} model loaded")
        fp_qk = snapshot_qk(model, layers)
        fp_grads = collect_ce_qk_grads(model, fit, layers, device, args.grad_batches)
        log(f"evaluation-point: offset={fit_offset} FP-point gradient ready")

        codes: Dict[int, Dict[str, AffineCode]] = {
            layer: {key: make_affine_code(fp_qk[layer][key], args.group_size, args.threshold_factor) for key in ("q", "k")}
            for layer in layers
        }
        apply_affine_patch(model, codes)
        affine_metrics = eval_metrics(model, device, val_eval, w2_eval, c4_eval)
        affine_fit = evaluate_nll(model, fit_eval, device)
        log(f"evaluation-point: offset={fit_offset} affine baseline ready metrics={with_ppl(affine_metrics)}")
        q_grads = collect_ce_qk_grads(model, fit, layers, device, args.grad_batches)
        log(f"evaluation-point: offset={fit_offset} quantized-point gradient ready")

        q_candidates: List[AffineEdit] = []
        fp_candidates: List[AffineEdit] = []
        for layer in layers:
            for key in ("q", "k"):
                q_candidates.extend(groupwise_qgp_candidates(layer, key, codes[layer][key], q_grads[layer][key]))
                fp_candidates.extend(groupwise_qgp_candidates(layer, key, codes[layer][key], fp_grads[layer][key]))
        pool = unique_candidates(q_candidates + fp_candidates)
        log(f"evaluation-point: offset={fit_offset} shared candidate pool built count={len(pool)}")
        rng = random.Random(args.seed + int(fit_offset))
        random_scores = {edit_id(edit): rng.random() for edit in pool}

        candidate_rows_path = split_dir / "candidate_rows.json"
        scored_edits_path = split_dir / "scored_edit_ids.json"
        candidate_rows = []
        scored = {"qgp": [], "fp_point": [], "reconstruction": [], "random": []}
        if candidate_rows_path.exists() and scored_edits_path.exists():
            candidate_rows = json.loads(candidate_rows_path.read_text())
            scored_ids = json.loads(scored_edits_path.read_text())
            edit_by_id_resume = {edit_id(edit): edit for edit in pool}
            for name, ids in scored_ids.items():
                for ident in ids:
                    edit = edit_by_id_resume[tuple(ident["id"])]
                    scored[name].append(edit_with_score(edit, float(ident["score"])))
            log(f"evaluation-point: offset={fit_offset} resumed scored candidate rows count={len(candidate_rows)}")
        else:
            for edit in pool:
                code = codes[int(edit.layer)][edit.key]
                ident = edit_id(edit)
                q_score = score_existing_affine_edit(code, q_grads[int(edit.layer)][edit.key], edit)
                fp_score = score_existing_affine_edit(code, fp_grads[int(edit.layer)][edit.key], edit)
                rec_score = reconstruction_score(code, edit)
                rand_score = random_scores[ident]
                row = {
                    "id": ident,
                    "layer": int(edit.layer),
                    "key": edit.key,
                    "q_score": float(q_score),
                    "fp_score": float(fp_score),
                    "reconstruction_score": float(rec_score),
                    "random_score": float(rand_score),
                }
                candidate_rows.append(row)
                scored["qgp"].append(edit_with_score(edit, q_score))
                scored["fp_point"].append(edit_with_score(edit, fp_score))
                scored["reconstruction"].append(edit_with_score(edit, rec_score))
                scored["random"].append(edit_with_score(edit, rand_score))

            for name in scored:
                scored[name].sort(key=lambda e: (-e.score, edit_id(e)))
            candidate_rows_path.write_text(json.dumps(candidate_rows, ensure_ascii=False))
            scored_edits_path.write_text(
                json.dumps(
                    {
                        name: [{"id": edit_id(edit), "score": float(edit.score)} for edit in edits]
                        for name, edits in scored.items()
                    },
                    ensure_ascii=False,
                )
            )
            log(f"evaluation-point: offset={fit_offset} scored candidate rows checkpointed count={len(candidate_rows)}")

        for name in scored:
            scored[name].sort(key=lambda e: (-e.score, edit_id(e)))

        single_rows = stratified_sample(candidate_rows, args.single_sample, args.seed + 1000 + int(fit_offset))
        edit_by_id = {edit_id(edit): edit for edit in pool}
        for idx, row in enumerate(single_rows):
            deltas = evaluate_one_edit(
                model,
                codes,
                edit_by_id[tuple(row["id"])],
                fit_eval,
                val_eval,
                w2_eval,
                c4_eval,
                device,
                affine_fit,
                affine_metrics,
            )
            row.update(deltas)
            if (idx + 1) % 64 == 0:
                (split_dir / "single_relocation_partial.json").write_text(json.dumps(single_rows[: idx + 1], indent=2))
                log(f"evaluation-point: offset={fit_offset} single-edit {idx + 1}/{len(single_rows)}")

        fixed_budget = {}
        layer_allocations = {}
        for name, ranked in scored.items():
            if args.allocation == "layer_balanced":
                chosen = select_layer_balanced_compatible(ranked, layers, args.layer_balanced_k)
            else:
                chosen = select_unique_compatible(ranked, args.edits_total)
            if len(chosen) != args.edits_total:
                raise RuntimeError(f"{name} could not select exact {args.edits_total} edits from shared pool")
            layer_allocations[name] = per_layer_counts(chosen)
            fixed_budget[name] = evaluate_patch(model, codes, chosen, val_eval, w2_eval, c4_eval, device, affine_metrics)
            log(f"evaluation-point: offset={fit_offset} fixed {name}: {fixed_budget[name]['delta_vs_affine_nll']}")

        q_ids = [tuple(e) for e in fixed_budget["qgp"]["selected_edit_ids"]]
        fp_ids = [tuple(e) for e in fixed_budget["fp_point"]["selected_edit_ids"]]
        rec_ids = [tuple(e) for e in fixed_budget["reconstruction"]["selected_edit_ids"]]
        q_set, fp_set, rec_set = set(q_ids), set(fp_ids), set(rec_ids)

        single = {
            "evaluated_count": len(single_rows),
            "spearman_qgp_vs_real_fit_gain": spearman([r["q_score"] for r in single_rows], [-r["fit_delta_nll"] for r in single_rows]),
            "spearman_fp_point_vs_real_fit_gain": spearman([r["fp_score"] for r in single_rows], [-r["fit_delta_nll"] for r in single_rows]),
            "spearman_reconstruction_vs_real_fit_gain": spearman([r["reconstruction_score"] for r in single_rows], [-r["fit_delta_nll"] for r in single_rows]),
            "spearman_qgp_vs_real_val_gain": spearman([r["q_score"] for r in single_rows], [-r["val_delta_nll"] for r in single_rows]),
            "spearman_fp_point_vs_real_val_gain": spearman([r["fp_score"] for r in single_rows], [-r["val_delta_nll"] for r in single_rows]),
            "spearman_qgp_vs_fp_point": spearman([r["q_score"] for r in single_rows], [r["fp_score"] for r in single_rows]),
            "spearman_qgp_vs_reconstruction": spearman([r["q_score"] for r in single_rows], [r["reconstruction_score"] for r in single_rows]),
            "beneficial_density_fit": float(np.mean([float(r["fit_delta_nll"]) < 0.0 for r in single_rows])),
            "beneficial_density_val": float(np.mean([float(r["val_delta_nll"]) < 0.0 for r in single_rows])),
            "qgp_top_stats_fit": top_stats(single_rows, "q_score", "fit_delta_nll"),
            "fp_point_top_stats_fit": top_stats(single_rows, "fp_score", "fit_delta_nll"),
            "reconstruction_top_stats_fit": top_stats(single_rows, "reconstruction_score", "fit_delta_nll"),
        }

        split_result = {
            "status": "complete",
            "fit_offset": int(fit_offset),
            "reproducibility": reproducibility,
            "protocol": {
                "same_q0": True,
                "same_shared_candidate_pool": True,
                "candidate_pool": "union of quantized-point and FP-point CPSR proposals, rescored by all objectives",
                "action_space_changed_by_fp_baseline": False,
                "single_sample": int(args.single_sample),
                "fixed_budget_relocations": int(args.edits_total),
                "allocation": (
                    "layer_balanced_coordinate_disjoint"
                    if args.allocation == "layer_balanced"
                    else "global_allocation_coordinate_disjoint"
                ),
                "layer_balanced_k": int(args.layer_balanced_k) if args.allocation == "layer_balanced" else None,
                "tie_breaking": "(-score, edit_id)",
                "layer_allocation_by_method": layer_allocations,
                "changed_coordinates_expected": int(args.edits_total * 2),
                "grad_batches": int(args.grad_batches),
            },
            "data": {
                "source": wikitext_source,
                "seq_len": args.seq_len,
                "batch_size": args.batch_size,
                "fit_batches": len(fit),
                "val_batches": len(val),
                "w2_batches": len(w2),
                "c4_batches": len(c4),
                "synthetic_fallback_allowed": False,
                "token_repeat_allowed": False,
            },
            "affine_baseline_metrics": with_ppl(affine_metrics),
            "affine_fit_nll": float(affine_fit),
            "candidate_pool_count": len(pool),
            "single_relocation": single,
            "fixed_budget": fixed_budget,
            "fixed_budget_overlap": {
                "qgp_fp_point_jaccard": float(len(q_set & fp_set) / max(1, len(q_set | fp_set))),
                "qgp_reconstruction_jaccard": float(len(q_set & rec_set) / max(1, len(q_set | rec_set))),
                "fp_point_reconstruction_jaccard": float(len(fp_set & rec_set) / max(1, len(fp_set | rec_set))),
            },
            "candidate_rows_sampled": single_rows,
            "timing_sec": time.time() - t0,
        }
        split_result_path.write_text(json.dumps(split_result, indent=2, ensure_ascii=False))
        split_summaries.append({k: v for k, v in split_result.items() if k != "candidate_rows_sampled"})
        (out / "partial_summary.json").write_text(json.dumps({"splits": split_summaries}, indent=2, ensure_ascii=False))
        del model
        torch.cuda.empty_cache()
        log(f"evaluation-point: offset={fit_offset} done in {time.time() - t0:.1f}s")

    def collect_delta(method: str, split_name: str) -> List[float]:
        return [float(s["fixed_budget"][method]["delta_vs_affine_nll"][split_name]) for s in split_summaries]

    methods = ["random", "reconstruction", "fp_point", "qgp"]
    aggregate = {}
    for method in methods:
        aggregate[method] = {}
        for split_name in ("val", "wikitext2_untouched", "c4_untouched"):
            vals = collect_delta(method, split_name)
            aggregate[method][split_name] = {
                "mean_delta_nll": float(np.mean(vals)),
                "std_delta_nll": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "improved_count": int(sum(v < 0.0 for v in vals)),
                "n": len(vals),
            }
    result = {
        "status": "complete",
        "experiment": "evaluation-point control: quantized-point vs FP-point task gradient",
        "run_id": args.run_id,
        "config": vars(args),
        "reproducibility": reproducibility,
        "allocation": (
            "layer_balanced_coordinate_disjoint"
            if args.allocation == "layer_balanced"
            else "global_allocation_coordinate_disjoint"
        ),
        "layer_balanced_k": int(args.layer_balanced_k) if args.allocation == "layer_balanced" else None,
        "aggregate": aggregate,
        "splits": split_summaries,
        "timing_sec": time.time() - started,
    }
    (out / "evaluation_point_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    log(f"evaluation-point: complete result={out / 'evaluation_point_result.json'}")


if __name__ == "__main__":
    main()
