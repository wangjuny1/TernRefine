"""Dataset splitting and language-model evaluation helpers."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import torch
import torch.nn.functional as F


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def parse_csv_ints(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def safe_ppl(nll: float) -> float:
    try:
        return float(math.exp(float(nll)))
    except OverflowError:
        return float("inf")


def with_ppl(metrics: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    return {key: {"nll": float(value), "ppl": safe_ppl(float(value))} for key, value in metrics.items()}


def tokenize_text(
    tokenizer: Any,
    text: str,
    n_batches: int,
    batch_size: int,
    seq_len: int,
    offset: int,
    *,
    allow_repeat: bool = False,
) -> List[torch.Tensor]:
    """Tokenize one contiguous window into ``seq_len + 1`` language-model batches."""

    if n_batches < 0 or batch_size <= 0 or seq_len <= 0 or offset < 0:
        raise ValueError("invalid split dimensions or offset")
    if n_batches == 0:
        return []
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    needed = n_batches * batch_size * (seq_len + 1)
    if ids.numel() < offset + needed:
        if not allow_repeat:
            raise RuntimeError(
                "not enough real tokens for requested split: "
                f"have={ids.numel()} need={offset + needed} offset={offset} "
                f"batches={n_batches} batch_size={batch_size} seq_len={seq_len}"
            )
        if ids.numel() == 0:
            raise RuntimeError("cannot repeat an empty token stream")
        reps = (offset + needed) // ids.numel() + 2
        ids = ids.repeat(reps)
    window = ids[offset : offset + needed]
    return [x.clone() for x in window.view(n_batches, batch_size, seq_len + 1)]


def read_arrow_text(path: Path) -> str:
    import pyarrow as pa
    import pyarrow.ipc as ipc

    chunks: List[str] = []
    with pa.memory_map(str(path), "r") as source:
        try:
            reader = ipc.open_file(source)
            batches = (reader.get_batch(i) for i in range(reader.num_record_batches))
        except Exception:
            source.seek(0)
            reader = ipc.open_stream(source)
            batches = iter(reader)
        for batch in batches:
            col = batch.column("text")
            chunks.extend(x for x in col.to_pylist() if isinstance(x, str) and x.strip())
    return "\n".join(chunks)


def read_wikitext_arrow_cache() -> Tuple[str, str]:
    cache_root = Path(os.environ.get("HF_DATASETS_CACHE", str(Path.home() / ".cache/huggingface/datasets")))
    candidates = list(cache_root.glob("wikitext/wikitext-2-raw-v1/0.0.0/*"))
    for base in candidates:
        train = base / "wikitext-train.arrow"
        valid = base / "wikitext-validation.arrow"
        if train.exists() and valid.exists():
            return read_arrow_text(train), read_arrow_text(valid)
    raise FileNotFoundError(f"wikitext arrow cache not found under {cache_root}")


def _load_wikitext_text(*, allow_synthetic_fallback: bool) -> Tuple[str, str, str]:
    try:
        from datasets import load_dataset

        train = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        valid = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
        train_text = "\n".join(str(x["text"]) for x in train if str(x["text"]).strip())
        valid_text = "\n".join(str(x["text"]) for x in valid if str(x["text"]).strip())
        return train_text, valid_text, "wikitext-2-raw-v1"
    except Exception as exc:
        try:
            train_text, valid_text = read_wikitext_arrow_cache()
            return train_text, valid_text, f"wikitext-2-raw-v1-arrow-cache-after-{type(exc).__name__}"
        except Exception as arrow_exc:
            if not allow_synthetic_fallback:
                raise RuntimeError(
                    "WikiText-2 is unavailable from Hugging Face and from the local Arrow cache; "
                    "synthetic fallback is disabled."
                ) from arrow_exc
            train_text = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 20000
            valid_text = "Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. " * 10000
            return train_text, valid_text, f"deterministic-fallback:{type(exc).__name__}:{type(arrow_exc).__name__}"


def build_wikitext_splits(
    tokenizer: Any,
    seq_len: int,
    batch_size: int,
    fit_batches: int,
    val_batches: int,
    untouched_batches: int,
    fit_token_offset: int = 0,
    val_token_offset: int = 0,
    allow_synthetic_fallback: bool = False,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], str]:
    """Build disjoint fitting, selection, and untouched WikiText-2 windows."""

    train_text, valid_text, source = _load_wikitext_text(
        allow_synthetic_fallback=allow_synthetic_fallback
    )
    allow_repeat = bool(allow_synthetic_fallback)
    fit = tokenize_text(
        tokenizer, train_text, fit_batches, batch_size, seq_len, fit_token_offset,
        allow_repeat=allow_repeat,
    )
    val = tokenize_text(
        tokenizer, valid_text, val_batches, batch_size, seq_len, val_token_offset,
        allow_repeat=allow_repeat,
    )
    untouched_offset = val_token_offset + val_batches * batch_size * (seq_len + 1)
    untouched = tokenize_text(
        tokenizer, valid_text, untouched_batches, batch_size, seq_len, untouched_offset,
        allow_repeat=allow_repeat,
    )
    return fit, val, untouched, source


def _collect_c4_text(limit: int = 8000) -> Tuple[str, str]:
    from datasets import load_dataset

    ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    chunks: List[str] = []
    for row in ds:
        text = str(row.get("text", "")).strip()
        if text:
            chunks.append(text)
        if len(chunks) >= limit:
            break
    return "\n".join(chunks), f"allenai/c4:en:validation:text:{len(chunks)}"


def build_splits(
    tokenizer: Any,
    seq_len: int,
    batch_size: int,
    fit_batches: int,
    val_batches: int,
    w2_batches: int,
    c4_batches: int,
    offset: int,
    allow_synthetic_fallback: bool = False,
):
    """Large-model split builder used by the Llama/PT2 examples."""

    train_text, valid_text, w2_source = _load_wikitext_text(
        allow_synthetic_fallback=allow_synthetic_fallback
    )
    source: Dict[str, str] = {"wikitext": w2_source}
    c4_text = ""
    if c4_batches > 0:
        try:
            c4_text, c4_source = _collect_c4_text()
            source["c4"] = c4_source
        except Exception as exc:
            if not allow_synthetic_fallback:
                raise RuntimeError("C4 is unavailable and synthetic fallback is disabled.") from exc
            source["c4"] = f"deterministic-fallback:{type(exc).__name__}:{exc}"
            c4_text = "Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris. " * 10000
    else:
        source["c4"] = "skipped"

    allow_repeat = bool(allow_synthetic_fallback)
    fit = tokenize_text(tokenizer, train_text, fit_batches, batch_size, seq_len, offset, allow_repeat=allow_repeat)
    val = tokenize_text(tokenizer, valid_text, val_batches, batch_size, seq_len, offset, allow_repeat=allow_repeat)
    untouched_offset = offset + val_batches * batch_size * (seq_len + 1)
    w2 = tokenize_text(tokenizer, valid_text, w2_batches, batch_size, seq_len, untouched_offset, allow_repeat=allow_repeat)
    c4 = tokenize_text(tokenizer, c4_text, c4_batches, batch_size, seq_len, offset, allow_repeat=allow_repeat) if c4_batches else []
    return fit, val, w2, c4, source


@torch.no_grad()
def evaluate_nll(model: torch.nn.Module, batches: Iterable[torch.Tensor], device: torch.device) -> float:
    """Mean next-token cross-entropy over pre-tokenized batches."""

    model.eval()
    total_nll = 0.0
    predictions = 0
    for batch in batches:
        x = batch[:, :-1].to(device)
        y = batch[:, 1:].to(device)
        logits = model(input_ids=x, use_cache=False).logits.float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        value = float(loss.detach().cpu().item())
        if not math.isfinite(value):
            raise RuntimeError("nonfinite evaluation loss")
        total_nll += value * y.numel()
        predictions += y.numel()
    if not predictions:
        raise RuntimeError("cannot evaluate NLL on an empty batch list")
    return total_nll / predictions


def eval_metrics(model, device, val_batches, w2_batches, c4_batches) -> Dict[str, float]:
    metrics = {
        "val": evaluate_nll(model, val_batches, device),
        "wikitext2_untouched": evaluate_nll(model, w2_batches, device),
    }
    if c4_batches:
        metrics["c4_untouched"] = evaluate_nll(model, c4_batches, device)
    return metrics


def build_c4_cached_batches(
    tokenizer: Any,
    seq_len: int,
    batch_size: int,
    n_batches: int,
    token_offset: int,
) -> List[torch.Tensor]:
    """Build C4 validation batches from cache, falling back to streaming download."""

    if n_batches <= 0:
        return []
    cache_root = Path(os.environ.get("HF_DATASETS_CACHE", str(Path.home() / ".cache/huggingface/datasets")))
    paths = sorted(cache_root.glob("allenai___c4/**/c4-validation.arrow"))
    needed = token_offset + n_batches * batch_size * (seq_len + 1)
    token_chunks: List[torch.Tensor] = []
    total = 0

    if paths:
        import pyarrow as pa
        import pyarrow.ipc as ipc

        for path in paths:
            with pa.memory_map(str(path), "r") as source:
                try:
                    reader = ipc.open_file(source)
                    record_batches = (reader.get_batch(i) for i in range(reader.num_record_batches))
                except Exception:
                    source.seek(0)
                    reader = ipc.open_stream(source)
                    record_batches = iter(reader)
                for record_batch in record_batches:
                    texts = record_batch.column("text").to_pylist()
                    for text in texts:
                        if not isinstance(text, str) or not text.strip():
                            continue
                        ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                        if ids.numel() == 0:
                            continue
                        token_chunks.append(ids.cpu())
                        total += int(ids.numel())
                        if total >= needed:
                            break
                    if total >= needed:
                        break
            if total >= needed:
                break
    else:
        c4_text, _ = _collect_c4_text(limit=20000)
        ids = tokenizer(c4_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].cpu()
        token_chunks.append(ids)
        total = int(ids.numel())

    if total < needed:
        raise RuntimeError(f"not enough C4 tokens: have={total} need={needed}")
    ids = torch.cat(token_chunks, dim=0)[token_offset:needed]
    return [x.clone() for x in ids.view(n_batches, batch_size, seq_len + 1)]
