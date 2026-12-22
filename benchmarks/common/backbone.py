"""Live HF backbone loader (incl. Qwen2.5-Omni Thinker) & frozen hidden-state extractor."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from causal_wm import AttachedSheafHandle, attach_to_model, load_augmented_model, save_augmented_adapter


@dataclass
class LoadedBackbone:
    """Attached frozen HF backbone with live CausalSheafLayer handle and tokenizer."""

    model: nn.Module
    tokenizer: Any
    handle: AttachedSheafHandle
    device: torch.device
    d_model: int
    adapter_dir: str | None


def _read_model_type(src: str, local_only: bool) -> str:
    cfg_file = Path(src) / "config.json"
    if cfg_file.is_file():
        return str(json.loads(cfg_file.read_text(encoding="utf-8")).get("model_type", ""))
    from transformers import AutoConfig

    return str(getattr(AutoConfig.from_pretrained(src, local_files_only=local_only), "model_type", ""))


def _pick_dtype(device: str) -> torch.dtype:
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.bfloat16
    return torch.float32


def _extract_last_hidden(out: Any) -> torch.Tensor:
    if hasattr(out, "hidden_states") and out.hidden_states:
        h: torch.Tensor = out.hidden_states[-1]
        return h
    if hasattr(out, "last_hidden_state") and isinstance(out.last_hidden_state, torch.Tensor):
        lh: torch.Tensor = out.last_hidden_state
        return lh
    raise RuntimeError(f"Backbone output {type(out)} did not expose hidden_states or last_hidden_state.")


def _forward_hidden(model: nn.Module, enc: dict[str, torch.Tensor]) -> torch.Tensor:
    out = model(**enc, output_hidden_states=True, return_dict=True)
    return _extract_last_hidden(out)


def load_and_attach_backbone(
    model_name: str, base_model_dir: str | None, out_adapter_dir: str | None, device: str
) -> LoadedBackbone:
    """Load read-only HF backbone (Thinker-only for Qwen2.5-Omni), attach CausalSheafLayer & verify."""
    if importlib.util.find_spec("transformers") is None:
        raise RuntimeError(
            "Optional dependency 'transformers' not installed. "
            "Install via: uv sync --extra benchmark"
        )
    from transformers import AutoModel, AutoTokenizer

    src = base_model_dir if base_model_dir is not None else model_name
    local_only = bool(base_model_dir)
    mtype = _read_model_type(src, local_only)
    dtype = _pick_dtype(device)
    dev = torch.device(device)

    if mtype == "qwen2_5_omni":
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration

        model: nn.Module = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            src, torch_dtype=dtype, local_files_only=local_only
        ).to(dev).eval()
    else:
        model = AutoModel.from_pretrained(src, torch_dtype=dtype, local_files_only=local_only).to(dev).eval()

    tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=local_only)
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    dummy = tokenizer(["Causal world model identity check."], return_tensors="pt", padding=True, truncation=True)
    dummy_dev = {k: v.to(dev) for k, v in dummy.items() if isinstance(v, torch.Tensor)}
    with torch.no_grad():
        base_h = _forward_hidden(model, dummy_dev).clone()

    handle = attach_to_model(model, freeze_base=True)
    with torch.no_grad():
        att_h = _forward_hidden(model, dummy_dev)
        max_diff = float((att_h - base_h).abs().max().item())
    if max_diff != 0.0:
        handle.detach()
        raise RuntimeError(f"Expected exact identity at gate=0.0, got max_abs_diff={max_diff:.3e}")

    saved_dir: str | None = None
    if out_adapter_dir is not None:
        saved_dir = str(save_augmented_adapter(handle, out_adapter_dir))
        handle.detach()
        handle = load_augmented_model(model, saved_dir, freeze_base=True)
        if not handle.sheaf.transition.verify_base_integrity():
            raise RuntimeError("Reloaded sidecar failed verify_base_integrity().")
    return LoadedBackbone(model, tokenizer, handle, dev, handle.sheaf.d_model, saved_dir)


def encode_texts_with_backbone(
    backbone: LoadedBackbone, texts: list[str], max_length: int = 192, batch_size: int = 8
) -> torch.Tensor:
    """Mean-pool last hidden states [N, d_model] in FP32 on CPU using frozen backbone (gate=0)."""
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = backbone.tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length
            )
            enc_dev = {k: v.to(backbone.device) for k, v in enc.items() if isinstance(v, torch.Tensor)}
            h = _forward_hidden(backbone.model, enc_dev).to(dtype=torch.float32)
            mask = enc_dev.get("attention_mask")
            if mask is not None:
                m = mask.to(dtype=torch.float32).unsqueeze(-1)
                pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
            else:
                pooled = h.mean(dim=1)
            chunks.append(pooled.cpu())
    return torch.cat(chunks, dim=0) if chunks else torch.zeros((0, backbone.d_model), dtype=torch.float32)
