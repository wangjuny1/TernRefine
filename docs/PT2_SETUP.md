# PT2 Setup

Strong-initializer examples depend on an external PT2 installation and model checkpoints. This artifact does not vendor PT2 source. Our runs pinned PT2 to upstream commit `9e943e6`; the runner takes `--pt2-root` and does not record the commit.

Expected external inputs:

- a PT2 checkout or installed package compatible with the runner;
- PT2 calibration caches or datasets;
- a Llama-2-7B model directory;
- a frozen PT2 checkpoint and sidecar export when using the fast-load path;
- enough GPU memory for Llama-2-7B.

The PT2 sidecar/export path records:

- ternary codes `T`;
- groupwise codebook parameters `mu` and `alpha`, decoded from PT2's **final returned quantized block `Q`** together with the frozen final ternary labels `T`. PT2's final AGA step can update `mu`/`alpha` after the last `update_ternary` call, so the last ternary update alone does not determine them;
- a `codebook_identifiable` mask. Single-state rows have an underdetermined unobserved grid, are reconstructed exactly for their observed state, and are excluded from CPSR candidate formation;
- frozen receiver-side labels `receiver_signs` for zero-state receivers;
- Q/K module mapping;
- SSR/permutation metadata when present;
- state hashes and reload/parity diagnostics.

For the Llama-2-7B strong-initializer example, the runner checks strict state parity before applying any TernRefine patch and stops with `status=NOT_RUN_STATE_PARITY_FAILED` if it does not pass. It evaluates the exact current PT2 `Q0` after APG selection and before patch application, and uses that paired `Q0` evaluation as the primary denominator for W2/C4 deltas. The selected patch is applied by restoring the exact Q/K checkpoint and writing only the selected donor/receiver coordinates; sidecar `mu` and `alpha` provide the new codeword values and are not used to reconstruct untouched weights.

The sidecar format is `TernRefine_PT2_TERNARY_SIDECAR_V3`. The loader accepts only V3; V2 sidecars lack the final-Q/T codebook decode and are rejected. The exporter requires a final `Q/T` reconstruction residual of at most `1e-6` before accepting the state.

## Full-state fast-load gate

When `PT2_CHECKPOINT` is used, the fast loader derives the expected module set from the live Llama decoder: seven PT2 decoder projections per layer (`q/k/v/o` and `up/gate/down`), which is 224 modules for Llama-2-7B. It rejects checkpoints with missing, duplicate, or unexpected modules, shape mismatches, non-bijective permutations, illegal or non-finite ternary states or codebook values, or declared counts that disagree with the actual module rows and encodings, and it does so before the Q/K sidecar parity gate runs. V2 mixed-state rows must declare `encoding` as `ternary` or `raw_weight`; ternary-only V1 rows may omit the field, but arbitrary labels are rejected. Ternary rows must use a strictly positive `alpha`, as the affine ternary codebook requires. The loader records a deterministic SHA-256 fingerprint of the complete deployed checkpoint state. The Q/K sidecar gate is an edit-scope parity check over the 64 edited Q/K modules; full-checkpoint completeness is a separate prerequisite.
