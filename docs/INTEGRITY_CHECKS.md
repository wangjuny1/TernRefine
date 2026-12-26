# Integrity Checks

How the released code handles the discrete action space, PT2 state loading, data
construction, and run manifests.

## PT2 final-state decoding

- Final PT2 `mu` and `alpha` are decoded from the quantizer's final returned
  `Q` together with frozen final ternary labels `T`.
- Sidecar export requires a final `Q/T` reconstruction residual of at most
  `1e-6`.
- Sidecar V3 stores `codebook_identifiable`; underdetermined single-state
  groups are reconstructed for their observed state but excluded from CPSR
  candidate formation.
- V2 sidecars are rejected.

## CPSR patch legality

- A compatible patch cannot reuse a donor or receiver coordinate.
- Donors must be occupied side states and receivers must be center states.
- Receiver-side labels are frozen by the initializer convention rather than
  sampled during patch construction.
- Model-scale random controls sample at most one relocation per selected
  quantization group and fail if the requested budget cannot be filled.
- Patch application checks exact groupwise side-state cardinality preservation.

## Complete PT2 fast-load state

- `ternrefine.pt2.checkpoint.load_full_pt2_state()` derives the expected PT2 decoder
  module set from the live model: seven projections per decoder layer
  (`q/k/v/o` plus `up/gate/down`).
- A checkpoint advertised as `FULL_STATE` is rejected when an expected module
  is missing, duplicated, or unexpected; declared counts disagree with actual
  encodings; shapes/permutations are invalid; ternary/codebook values are
  illegal or non-finite; a V2 module `encoding` is not exactly `ternary` or
  `raw_weight`; or any ternary codebook has non-positive `alpha`. Legacy V1
  rows may omit `encoding` because V1 is ternary-only; arbitrary labels are
  still rejected.
- For a 32-layer Llama-2-7B deployment, this contract requires 224 decoder
  modules. A Q/K-only 64-module snapshot cannot pass as a full PT2 state.
- The loader records a deterministic complete-state SHA-256 fingerprint. The
  later 64-module Q/K parity gate is an edit-scope parity check only.

## Formal data construction

- Formal evaluation runners disable synthetic data fallback.
- Formal Llama split tokenization also disables token-stream repetition: an
  undersized real WikiText-2/C4 window raises an error rather than silently
  wrapping around and duplicating tokens.
- The synthetic-fallback and repetition paths are for local tensor-plumbing
  checks; no result in this artifact is produced through them.

## Run manifests

The OPT-350M and Llama-2-7B evaluation-point runners record the model and
optional revision, tokenizer reference, seed, Python/PyTorch/CUDA/cuDNN/GPU,
and package versions in result JSONs. Patch legality audits and split metadata
remain part of each experiment result.

## Validation

Run before packaging:

```bash
python -m compileall -q src examples tests
python -m unittest discover -s tests -v
```
