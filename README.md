<div align="center">

<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.svg">
    <img src="docs/assets/wordmark.svg" alt="TernRefine" width="320">
  </picture>
</h1>

**Gradient-Guided Fixed-Capacity Refinement of Ternary LLMs**

**Junyi Wang** · University of Electronic Science and Technology of China

[![Python](https://img.shields.io/badge/Python-3.10%2B-234F89?style=flat-square&labelColor=283D55)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1%2B-116B83?style=flat-square&labelColor=283D55)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-08766D?style=flat-square&labelColor=283D55)](LICENSE)

**[Quick start](#quick-start) · [Paper results](#paper-results) · [Reproduction](#reproduction) · [Implementation](#implementation) · [Citation](#citation)**

</div>

TernRefine improves a frozen ternary model by changing **where** side states are assigned. Each move returns one weight to the center codeword and promotes another in the same group. Both the codebook and the number of occupied side states in every group stay fixed.

![TernRefine uses one gradient at the deployed model to rank legal exchanges, then stops at the first validation non-improvement.](docs/assets/overview.png)

## Quick start

Run the method on two toy groups with a CPU build of PyTorch. No checkpoints, tokens, or dataset downloads are needed for the demo or tests.

```bash
git clone https://github.com/wangjuny1/TernRefine.git
cd TernRefine
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install -e .
python examples/cpu_demo.py
python -m unittest discover -s tests
```

The demo computes a single gradient and evaluates prefixes of the same ranking on a separate target. The second relocation undoes the validation gain, so APG keeps the first.

```text
K=0  selection loss=8.0  changed coordinates=0
K=1  selection loss=0.0  changed coordinates=2
K=2  selection loss=8.0  changed coordinates=4
Selected K=1  |  group counts preserved
```

## Paper results

**Where should the gradient be evaluated?** With the same legal pool and 16 relocations per layer, ranking at the deployed ternary model improves WikiText-2 in all eight fits across the two controls. C4 transfer is less consistent on Llama.

| Model | Fits | WikiText-2 ΔNLL · ternary gradient | WikiText-2 ΔNLL · FP gradient | C4 ΔNLL · ternary gradient |
| --- | ---: | ---: | ---: | ---: |
| OPT-350M | 5 | **−0.0627** | +0.1075 | −0.0653 |
| Llama-2-7B | 3 | **−0.0682** | +0.0060 | −0.0043 |

Mean changes from the affine baseline, Table 2. Lower is better. The C4 loss decreases in one of the three Llama fits.

**How much remains after PT²?** Each cell shows perplexity before refinement and the mean after validation-selected refinement over fits 0, 17 and 33 (Table 1).

| Model | WikiText-2 ↓ | C4 ↓ |
| --- | ---: | ---: |
| Llama-2-7B | 11.6430 → **10.7769** | 24.3244 → **21.7451** |
| Qwen3-8B | 49.204 → **32.844** | 175.976 → **107.441** |

These are manuscript results. The CPU demo illustrates the algorithm on synthetic weights.

## Reproduction

Use a separate Python 3.11 environment for model runs. The example below targets CUDA 12.4. Choose a compatible PyTorch build for your GPU.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1
python -m pip install -r requirements.txt
python -m pip install -e .
```

| Experiment | Command | Required assets |
| --- | --- | --- |
| OPT-350M · fixed budget | `bash reproduce/eval_point_opt350m.sh` | OPT-350M, WikiText-2, C4 |
| Llama-2-7B · fixed budget | `MODEL_PATH=/path/to/llama2 bash reproduce/eval_point_llama2.sh` | Authorized model weights and both datasets |
| Llama-2-7B · PT² + APG | `bash reproduce/llama2_pt2.sh` | [PT² setup](docs/PT2_SETUP.md), V3 sidecar and reference metrics |

Run any wrapper with `--help` for its environment variables. The runners accept extra CLI flags. Set a new `RUN_ID` when changing settings, model contents or data. Cached results are specific to the original configuration.

```bash
# Appendix control, with global allocation instead of the default 16 per layer
RUN_ID=opt-global bash reproduce/eval_point_opt350m.sh --allocation global_allocation
python scripts/audit_patch.py --result results/eval_point_opt350m/opt-global/evaluation_point_result.json
```

The audit checks recorded counts, gates and finite values. Verifying the weights themselves requires the original model and state. The YAML files in [protocols](protocols) document experiment settings. The runners read CLI arguments.

> **Release scope** · The Qwen PT² and downstream evaluations are documented separately. This release does not include a verified Qwen checkpoint, a downstream harness runner, external PT² source, weights, or datasets.

[Claims and commands](CLAIMS_TO_COMMANDS.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Integrity checks](docs/INTEGRITY_CHECKS.md) · [Qwen status](docs/QWEN_PT2_STATUS.md)

## Implementation

| Stage | Paper | Code |
| --- | --- | --- |
| **CPSR** · exchange a donor and receiver without changing group capacity | §4.2 | [cpsr.py](src/ternrefine/method/cpsr.py) |
| **QGP** · score legal relocations by `−⟨G, ΔQ⟩` at the deployed weights | §4.3 | [qgp.py](src/ternrefine/method/qgp.py) |
| **APG** · select a layer-balanced prefix from a frozen ranking | §4.4 | [apg.py](src/ternrefine/method/apg.py) |

The full pipeline starts at **K = 0**. A tie or increase in selection loss stops growth. If the first trial fails, the original model is returned. A prefix of K moves in each of L layers changes exactly 2KL ternary indices. The center codeword can be nonzero, so this constraint counts side states, not numerical zeros.

## Citation

```bibtex
@misc{wang_ternrefine,
  author = {Junyi Wang},
  title  = {{TernRefine}: Gradient-Guided Fixed-Capacity Refinement of Ternary {LLMs}},
  url    = {https://github.com/wangjuny1/TernRefine}
}
```

[MIT license](LICENSE) · Third-party models and data retain their own terms.
