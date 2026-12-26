"""Official PT2 evaluator bridge used by the strong-initializer runner."""

from __future__ import annotations

import importlib
from typing import Dict

import torch

from ternrefine.evaluation.controls import finite_metrics


def official_metrics(model: torch.nn.Module, model_path: str, device: torch.device, pt2_data_root: str, seqlen: int) -> Dict[str, float]:
    data = importlib.import_module("pt2_llm.data")
    evaluator = importlib.import_module("pt2_llm.eval_ppl")
    _, w2_test = data.get_loaders("wikitext2", seed=0, seqlen=seqlen, model=model_path)
    _, c4_test = data.get_loaders("c4", seed=0, seqlen=seqlen, model=model_path)
    eval_fn = evaluator.llama_eval
    w2 = float(eval_fn(model, w2_test, device, "wikitext2", False, seqlen))
    c4 = float(eval_fn(model, c4_test, device, "c4", False, seqlen))
    result = {"wikitext2_ppl": w2, "c4_ppl": c4}
    if not finite_metrics(result):
        raise RuntimeError(f"official evaluator returned nonfinite metrics: {result}")
    return result
