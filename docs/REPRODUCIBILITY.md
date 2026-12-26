# Reproducibility Notes

Entry points in this release:

| Component | Command |
| --- | --- |
| CPU invariant checks | `python -m unittest discover -s tests` |
| OPT-350M evaluation-point mechanism control | `bash reproduce/eval_point_opt350m.sh --help` |
| Llama-2-7B Q-point vs FP-point control | `bash reproduce/eval_point_llama2.sh --help` |
| Llama-2-7B PT2 + TernRefine example | `bash reproduce/llama2_pt2.sh --help` |

The package covers the released paper evidence and its integrity checks. Raw logs, checkpoints, caches, cluster-specific launch files, and auxiliary runners outside that scope are excluded.

The YAML files in `protocols/` are protocol documentation, not configuration inputs. The executable settings are passed through each runner's command-line interface and should be recorded in the run manifest.

The OPT control defaults to the paper's layer-balanced budget of 16 relocations per layer (384 relocations and 768 changed coordinates). The Appendix global-allocation control is selected with `--allocation global_allocation`; the result manifest records which allocation was used. The Llama control is a separate three-split ordinary-affine replication: fit indices `0/17/33`, offsets `0/34816/67584`, all 32 decoder layers and 64 Q/K modules, a shared legal Q/FP pool, layer-balanced `K=16` per layer, 512 relocations, and 1024 changed coordinates. Neither control uses downstream data for selection, refitting, QAT, or reranking.

## Source Layout

The Python package is split by responsibility rather than by experiment number:

- `ternrefine.method`: CPSR, QGP, APG, patch legality, and state audits;
- `ternrefine.adapters`: architecture/state adapters exposing frozen Q/K and affine ternary states;
- `ternrefine.evaluation`: data, one-backward gradient collection, and matched-control helpers;
- `ternrefine.pt2`: PT2 interoperability, split into codebook decoding, export instrumentation, artifact reload/parity, exact patching, checkpoint loading, and deployment helpers.

The examples under `examples/` contain the experiment orchestration; the reusable modules use names that follow the paper's terminology.

## Data Boundaries

TernRefine uses separate roles for fitting, APG selection, and final evaluation:

- the fitting split computes the single quantized-point task gradient;
- the APG selection split chooses the prefix length, including the possibility of returning `K=0` / the original `Q0`;
- WikiText2/C4 test and downstream tasks are evaluated only after patch selection;
- downstream tasks are never used for patch selection.

## External Assets

These assets must come from the user or the cluster environment:

- pretrained OPT-350M or Llama-2-7B model directories, or equivalent Hugging Face identifiers when downloads are permitted;
- calibration/evaluation data caches;
- a compatible external PT2 checkout for the strong-initializer examples;
- CUDA GPU resources for the model-scale examples.

The `.gitignore` excludes model weights, checkpoints, caches, raw results, and credentials.

The evaluation runners disable the synthetic data fallback: if WikiText-2 or C4 is unavailable from the real dataset or an explicit cache, the runner stops rather than falling back to placeholder text. The Llama split builder also disables token-stream repetition, so a requested real window that is too short stops the run instead of wrapping around and reusing earlier tokens.

The OPT-350M and Llama-2-7B evaluation-point result JSONs carry a reproducibility manifest with model/tokenizer reference, optional Hugging Face revision, seed, Python/PyTorch/CUDA/cuDNN/GPU information, and relevant package versions. Split indices/offsets and patch legality diagnostics are recorded in the experiment payload.

## Provenance and receiver convention

Language-model robustness controls and downstream evaluation endpoints are independent result families. A downstream endpoint is never used to select a patch, and a loss improvement is only presented as a downstream improvement after a separate evaluator run.

For ordinary-affine codes the receiver sign comes from the pre-quantization residual `W_FP - mu_g` at candidate construction time. For an external PT2 initializer, receiver signs are frozen in the exported sidecar as `receiver_signs`, and reload fails if this metadata is absent. The exporter derives the label once during sidecar creation and then treats it as part of the initializer state; candidate scoring and patch application do not re-infer PT2 receiver labels.

For PT2 sidecars, the final discrete labels `T` are captured from PT2's last ternary update, while `mu` and `alpha` are **decoded from the final quantizer return `Q` together with that frozen `T`**. This matters because PT2's final AGA step can update the affine grid after the last `update_ternary` call. The exporter records `mu_alpha_source=exact_decode_from_final_pt2_q_and_T`, requires a final `Q/T` reconstruction residual of at most `1e-6`, and marks single-state (underdetermined) groups as `codebook_identifiable=False`; those groups are excluded from CPSR.

## Expected Scope of Claims

This artifact supports inspection of the algorithm, the quantized-point-vs-FP-point evaluation control, and one large-model PT2 deployment example. It does not contain every appendix ablation or every model-family runner.

## Large-Model Candidate Preselection

The large-model implementation uses two exact reductions for the tested APG grid. First, each quantization group is projected to its single best first-order legal relocation, as specified by Eq. (20). Second, the PT2 runner retains the top proposals from each Q/K module before forming the layer ranking; it requires this retention count to be at least the largest tested APG prefix. Since APG never requests more than that many relocations from a layer, the per-module retention cannot remove a candidate that could enter a tested layer prefix. The selected patch is still audited for coordinate-disjointness, finite weights, legal ternary states, and exact groupwise side-state cardinality.

APG curves include a `K=0` validation row. The first nonzero prefix is accepted only if it strictly improves over this baseline row.

For the strong-PTQ example, the primary W2/C4 delta is computed by paired evaluation on the exact current deployment: after APG freezes `K*`, the runner evaluates `Q0`, applies the selected legal patch, evaluates `Q0 + Delta`, and reports `delta_vs_current_q0_nll`. Patch application starts from the exact saved Q/K checkpoint and writes only the selected donor/receiver coordinates; unedited coordinates are not reconstructed from the sidecar `mu/alpha/T`. Result gates therefore report both ternary-state changed coordinates and deployed-weight changed coordinates. The older saved PT2 reference JSON is kept as a sanity check and provenance record.

APG policy lives only in `ternrefine.method.apg`; `ternrefine.pt2.deployment` connects a frozen PT2 state to that implementation. Protocol fields, logs, result files, and curve names follow the paper's APG terminology.

## Matched-random legality and full-state loading

Random affine controls are generated in the same CPSR action space as the guided method: receiver side labels come from the initializer convention, coordinates cannot be reused, and the model-scale control samples at most one relocation from a quantization group. Patch application raises if a donor/receiver is illegal or if the exact groupwise side-state cardinality changes.

For the optional Llama PT2 fast-load path, a checkpoint advertised as a full state must contain the complete seven-module-per-decoder-layer PT2 module set. The loader checks the module set against the actual model structure instead of trusting checkpoint `module_count` metadata, rejects arbitrary encoding labels (V2 rows must be explicitly `ternary` or `raw_weight`; ternary-only V1 rows may omit the field), requires strictly positive `alpha` for ternary codebooks, and records a full-state SHA-256 fingerprint. The subsequent 64-module Q/K sidecar parity check covers the edit scope only.
