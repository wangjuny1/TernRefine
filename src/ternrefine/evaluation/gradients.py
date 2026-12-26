"""Single-pass task-gradient collection for QGP evaluation."""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F

from ternrefine.adapters.transformer import target_qk


def collect_ce_qk_grads(
    model: torch.nn.Module,
    batches: List[torch.Tensor],
    layers: Sequence[int],
    device: torch.device,
    grad_batches: int,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Collect one averaged CE backward signal on the frozen Q/K edit scope."""

    if grad_batches <= 0:
        raise ValueError("grad_batches must be positive")
    if not batches:
        raise RuntimeError("gradient fitting split is empty")
    if grad_batches > len(batches):
        raise ValueError("grad_batches exceeds the fitting split")
    old_modes = [(module, module.training) for module in model.modules()]
    old_requires_grad = {name: p.requires_grad for name, p in model.named_parameters()}
    try:
        for p in model.parameters():
            p.requires_grad_(False)
        for layer in layers:
            refs = target_qk(model, int(layer))
            # fused Q/K can share one parameter, so this may run twice on the same tensor
            refs["q"].module.weight.requires_grad_(True)
            refs["k"].module.weight.requires_grad_(True)

        model.eval()
        model.zero_grad(set_to_none=True)
        used = min(int(grad_batches), len(batches))
        for batch in batches[:used]:
            x = batch[:, :-1].to(device)
            y = batch[:, 1:].to(device)
            logits = model(input_ids=x, use_cache=False).logits.float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) / used
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite fitting loss")
            loss.backward()

        grads: Dict[int, Dict[str, torch.Tensor]] = {}
        for layer in layers:
            refs = target_qk(model, int(layer))
            grads[int(layer)] = {}
            for key in ("q", "k"):
                grad = refs[key].module.weight.grad
                if grad is None:
                    raise RuntimeError(f"missing gradient for layer={layer} key={key}")
                grads[int(layer)][key] = (
                    refs[key].rows(grad).detach().float().cpu().clone()
                )
        return grads
    finally:
        model.zero_grad(set_to_none=True)
        for module, mode in old_modes:
            module.training = mode
        for name, p in model.named_parameters():
            p.requires_grad_(old_requires_grad[name])


def collect_grads(model, fit, layers, device, grad_batches):
    """Short alias used by the large-model runners."""
    return collect_ce_qk_grads(model, fit, layers, device, grad_batches)
