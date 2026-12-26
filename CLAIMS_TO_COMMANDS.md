# Claims to Commands

Map from the paper evidence in this package to executable commands or protocol files.

| Paper evidence | Artifact support | Command or file | Notes |
| --- | --- | --- | --- |
| CPSR legality and APG `K=0` stopping invariant | Executable CPU check | `python -m unittest discover -s tests` | Does not require model weights or datasets. |
| Core OPT-350M evaluation-point control | Executable GPU/ML runner | `bash reproduce/eval_point_opt350m.sh --help` | Uses the paper default 16 relocations per layer; synthetic fallback is disabled for formal runs and the result records model/revision, seed, environment, and split metadata. |
| Llama-2-7B Q-point vs FP-point control | Executable GPU/ML runner | `bash reproduce/eval_point_llama2.sh --help` | Uses one shared legal CPSR pool and changes only the gradient evaluation point. Formal split construction rejects synthetic fallback and token-stream repetition. |
| Llama-2-7B strong-PTQ TernRefine/APG example | Executable GPU/ML runner with external PT2 assets | `bash reproduce/llama2_pt2.sh --help` | Requires a PT2 checkout, model path, exported sidecar, and PT2 reference JSON. Primary W2/C4 deltas are paired against the exact current `Q0`. If `PT2_CHECKPOINT` is used, the loader requires the complete 7-modules-per-layer PT2 decoder state before Q/K parity is evaluated. |
| Strong-PTQ sidecar format and parity expectations | Protocol/documentation | `docs/PT2_SETUP.md`, `docs/REPRODUCIBILITY.md` | V3 sidecars decode the final post-AGA codebook from returned `Q` + frozen `T`, include frozen `receiver_signs` and `codebook_identifiable`, and reject stale sidecars missing these fields. |
| Released legality/state/data guardrails | Protocol/documentation | `docs/INTEGRITY_CHECKS.md` | CPSR compatibility, full-state PT2 loading, formal token-window handling, and run-manifest checks. |
| Qwen PT2 conditional status | Documentation only | `docs/QWEN_PT2_STATUS.md` | Qwen experiments are not a strict parity PASS path in this artifact. |
| Standard downstream evaluation tables | Protocol description only | `protocols/llama2_pt2.yaml` | This artifact does not include a downstream lm-evaluation-harness runner. |

Raw result directories, large checkpoints, dataset caches, cluster-specific launch files, and auxiliary runners outside the released evidence scope are excluded.
