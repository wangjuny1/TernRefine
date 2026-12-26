"""Architecture adapters for the Q/K projection scope used by TernRefine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import torch


@dataclass
class ProjectionRef:
    """A named projection, optionally represented by a row slice of one Linear."""

    module: torch.nn.Module
    start: int
    end: int
    name: str
    row_ids: torch.Tensor | None = None

    def rows(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.row_ids is None:
            return tensor[self.start : self.end]
        return tensor.index_select(0, self.row_ids.to(tensor.device))

    @property
    def weight(self) -> torch.Tensor:
        return self.rows(self.module.weight)


def architecture_name(model: torch.nn.Module) -> str:
    model_type = str(getattr(getattr(model, "config", None), "model_type", ""))
    if model_type == "opt" or (hasattr(model, "model") and hasattr(model.model, "decoder")):
        return "opt"
    if model_type in {"llama", "mistral", "qwen2", "qwen3"} or (
        hasattr(model, "model") and hasattr(model.model, "layers")
    ):
        return "separate_qk"
    if model_type in {"gpt_neox", "pythia"} or hasattr(model, "gpt_neox"):
        return "gpt_neox"
    raise RuntimeError(
        "Unsupported architecture for TernRefine adapter: "
        f"model_type={model_type!r}; expected OPT, Llama/Qwen-style separate Q/K, or GPT-NeoX/Pythia"
    )


def get_decoder_layers(model: torch.nn.Module) -> Sequence[torch.nn.Module]:
    arch = architecture_name(model)
    if arch == "opt":
        return model.model.decoder.layers
    if arch == "separate_qk":
        return model.model.layers
    return model.gpt_neox.layers


def get_layer(model: torch.nn.Module, layer_idx: int) -> torch.nn.Module:
    return get_decoder_layers(model)[layer_idx]


def target_modules(model: torch.nn.Module, layer_idx: int) -> Dict[str, ProjectionRef]:
    """Return the q/k/v/o projection refs for one decoder layer."""

    arch = architecture_name(model)
    layer = get_layer(model, layer_idx)
    if arch == "opt":
        attn = layer.self_attn
        return {
            "q": ProjectionRef(attn.q_proj, 0, attn.q_proj.out_features, "q_proj"),
            "k": ProjectionRef(attn.k_proj, 0, attn.k_proj.out_features, "k_proj"),
            "v": ProjectionRef(attn.v_proj, 0, attn.v_proj.out_features, "v_proj"),
            "o": ProjectionRef(attn.out_proj, 0, attn.out_proj.out_features, "out_proj"),
        }
    if arch == "separate_qk":
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
        if attn is None or not hasattr(attn, "q_proj") or not hasattr(attn, "k_proj"):
            raise RuntimeError(f"layer {layer_idx} has no recognized separate q/k projection")
        refs = {
            "q": ProjectionRef(attn.q_proj, 0, attn.q_proj.out_features, "q_proj"),
            "k": ProjectionRef(attn.k_proj, 0, attn.k_proj.out_features, "k_proj"),
        }
        if hasattr(attn, "v_proj"):
            refs["v"] = ProjectionRef(attn.v_proj, 0, attn.v_proj.out_features, "v_proj")
        if hasattr(attn, "o_proj"):
            refs["o"] = ProjectionRef(attn.o_proj, 0, attn.o_proj.out_features, "o_proj")
        return refs

    attention = layer.attention
    fused = attention.query_key_value
    hidden = int(getattr(model.config, "hidden_size"))
    if int(fused.out_features) != 3 * hidden:
        raise RuntimeError(
            "GPT-NeoX adapter expected query_key_value.out_features == 3 * hidden_size; "
            f"got {fused.out_features} vs {3 * hidden}"
        )
    # GPT-NeoX packs [head, Q/K/V, head_dim], interleaving heads.
    heads = int(model.config.num_attention_heads)
    if heads <= 0 or hidden % heads:
        raise RuntimeError("invalid GPT-NeoX attention dimensions")
    indices = torch.arange(3 * hidden).reshape(heads, 3, hidden // heads)
    refs = {
        key: ProjectionRef(fused, 0, hidden, f"query_key_value[{key}]", indices[:, i].reshape(-1))
        for i, key in enumerate(("q", "k", "v"))
    }
    refs["o"] = ProjectionRef(attention.dense, 0, attention.dense.out_features, "dense")
    return refs


def target_qk(model: torch.nn.Module, layer_idx: int) -> Dict[str, ProjectionRef]:
    refs = target_modules(model, layer_idx)
    return {"q": refs["q"], "k": refs["k"]}


def projection_weight(ref: ProjectionRef) -> torch.Tensor:
    return ref.weight


def set_projection_weight(ref: ProjectionRef, weight: torch.Tensor) -> None:
    if tuple(weight.shape) != tuple(ref.weight.shape):
        raise RuntimeError(
            f"projection shape mismatch for {ref.name}: got={tuple(weight.shape)} expected={tuple(ref.weight.shape)}"
        )
    with torch.no_grad():
        target = ref.module.weight
        values = weight.to(target)
        if ref.row_ids is None:
            target[ref.start : ref.end].copy_(values)
        else:
            target.index_copy_(0, ref.row_ids.to(target.device), values)


def snapshot_qk(model: torch.nn.Module, layers: Sequence[int], *, preserve_dtype: bool = False):
    """Snapshot the deployed Q/K scope on CPU."""

    out = {}
    for layer in layers:
        out[layer] = {}
        for key, ref in target_qk(model, layer).items():
            tensor = ref.weight.detach().cpu().clone()
            out[layer][key] = tensor if preserve_dtype else tensor.float()
    return out


def restore_qk(model: torch.nn.Module, snapshot) -> None:
    for layer, values in snapshot.items():
        refs = target_qk(model, int(layer))
        for key, weight in values.items():
            set_projection_weight(refs[key], weight)
