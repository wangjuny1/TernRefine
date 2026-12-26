# Qwen PT2 status

Qwen3-8B is not a strict large-model reproduction target in this compact
release. The external PT2 initializer can be inspected through the
sidecar adapter. This package does not establish that a Qwen PT2 checkpoint
passes the deployed-state export/reload parity gate.

For an external Qwen checkpoint, the following are reported separately:

- targeted layer/module capture completeness;
- finite and legal ternary states, codebook values, and SSR permutation;
- sidecar/checkpoint agreement in the deployed coordinate system;
- exact discrete-state parity before applying any dtype-aware numerical tolerance.

No strict parity pass for Qwen3-8B is included. The large-model runnable
example here is Llama-2-7B, and its external PT2 state still requires an
independent audit.
