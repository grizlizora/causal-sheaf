"""Transformer block discovery and hidden-dimension inference helpers for model attachment."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

_BLOCK_PATHS = (
    "thinker.model.layers", "language_model.model.layers", "model.layers",
    "transformer.h", "gpt_neox.layers", "encoder.layer", "encoder.layers", "layers",
)


def get_nested_attr(obj: Any, dotted: str) -> Any:
    """Resolve a dotted attribute path on a PyTorch module or config object."""
    for part in dotted.split("."):
        if (obj := getattr(obj, part, None)) is None:
            return None
    return obj


def discover_block_list(model: nn.Module) -> tuple[str, nn.ModuleList]:
    """Locate the primary Transformer block nn.ModuleList on a PyTorch model."""
    for path in _BLOCK_PATHS:
        if isinstance((cand := get_nested_attr(model, path)), nn.ModuleList) and len(cand) > 0:
            return path, cand
    cands = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.ModuleList) and len(m) > 0]
    if not cands:
        raise ValueError("Could not auto-discover a Transformer nn.ModuleList; attach manually via hook.")
    return max(cands, key=lambda pair: len(pair[1]))


def infer_d_model(model: nn.Module, target_block: nn.Module) -> int:
    """Infer hidden dimension d_model from model config or target block layers."""
    cfg = getattr(model, "config", None)
    for sub in ("thinker_config.text_config", "thinker_config", "text_config", ""):
        node = get_nested_attr(cfg, sub) if (cfg is not None and sub) else cfg
        for key in ("hidden_size", "n_embd", "d_model"):
            if isinstance((val := getattr(node, key, None) if node is not None else None), int) and val > 0:
                return val
    for mod in target_block.modules():
        if isinstance(mod, nn.LayerNorm) and len(mod.normalized_shape) == 1:
            return int(mod.normalized_shape[0])
        if isinstance(mod, nn.Linear):
            return int(mod.in_features)
    raise ValueError("Could not infer d_model from model.config or target block; pass d_model=... explicitly.")
