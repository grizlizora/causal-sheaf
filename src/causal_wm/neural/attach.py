"""Universal 1-line PyTorch/HF model attachment + portable sidecar save/load (zero TUI bloat)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle

from causal_wm.neural.checkpoint import extract_block_hidden, read_adapter_manifest, write_adapter_sidecar
from causal_wm.neural.sheaf_layer import CausalSheafLayer, SheafLayerOutput

_BLOCK_PATHS = (
    "thinker.model.layers", "language_model.model.layers", "model.layers",
    "transformer.h", "gpt_neox.layers", "encoder.layer", "encoder.layers", "layers",
)


def _get_attr(obj: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        if (obj := getattr(obj, part, None)) is None:
            return None
    return obj


def _discover_block_list(model: nn.Module) -> tuple[str, nn.ModuleList]:
    for path in _BLOCK_PATHS:
        if isinstance((cand := _get_attr(model, path)), nn.ModuleList) and len(cand) > 0:
            return path, cand
    cands = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.ModuleList) and len(m) > 0]
    if not cands:
        raise ValueError("Could not auto-discover a Transformer nn.ModuleList; attach manually via hook.")
    return max(cands, key=lambda pair: len(pair[1]))


def _infer_d_model(model: nn.Module, target_block: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    for sub in ("thinker_config.text_config", "thinker_config", "text_config", ""):
        node = _get_attr(cfg, sub) if (cfg is not None and sub) else cfg
        for key in ("hidden_size", "n_embd", "d_model"):
            if isinstance((val := getattr(node, key, None) if node is not None else None), int) and val > 0:
                return val
    for mod in target_block.modules():
        if isinstance(mod, nn.LayerNorm) and len(mod.normalized_shape) == 1:
            return int(mod.normalized_shape[0])
        if isinstance(mod, nn.Linear):
            return int(mod.in_features)
    raise ValueError("Could not infer d_model from model.config or target block; pass d_model=... explicitly.")


@dataclass
class AttachedSheafHandle:
    """Live attachment handle returned by attach_to_model() with .detach() & .save()."""
    model: nn.Module
    sheaf: CausalSheafLayer
    block_path: str
    block_index: int
    hook_handle: RemovableHandle
    last_output: SheafLayerOutput | None = None

    def detach(self) -> None: self.hook_handle.remove()

    def save(self, adapter_dir: str | Path) -> Path:
        return write_adapter_sidecar(self.sheaf, self.block_path, self.block_index, adapter_dir)


def _register_hook(
    model: nn.Module, block_path: str, blocks: nn.ModuleList, block_index: int,
    sheaf: CausalSheafLayer, freeze_base: bool,
) -> AttachedSheafHandle:
    if freeze_base:
        for p in model.parameters():
            p.requires_grad = False
    box: list[AttachedSheafHandle | None] = [None]

    def _hook(_mod: nn.Module, _inp: tuple[Any, ...], output: Any) -> Any:
        h, kind = extract_block_hidden(output)
        if h is None:
            return output
        if sheaf.training != model.training:
            sheaf.train(model.training)
        if sheaf.gate.device != h.device or (h.is_floating_point() and sheaf.gate.dtype != h.dtype):
            sheaf.to(device=h.device, dtype=h.dtype)
        out = sheaf(h)
        if box[0] is not None:
            box[0].last_output = out
        if kind != "model_output":
            return out.hidden_states if kind == "tensor" else (out.hidden_states, *output[1:])
        output.last_hidden_state = out.hidden_states
        return output

    hk = blocks[block_index].register_forward_hook(_hook)
    handle = AttachedSheafHandle(model, sheaf, block_path, block_index, hk)
    box[0] = handle
    return handle


def attach_to_model(
    model: nn.Module, layer_idx: int | None = None, freeze_base: bool = True, **sheaf_kwargs: Any
) -> AttachedSheafHandle:
    """Attach CausalSheafLayer to any PyTorch/HF Transformer in 1 line (exact identity at gate=0)."""
    block_path, blocks = _discover_block_list(model)
    idx = (len(blocks) // 2) if layer_idx is None else (layer_idx % len(blocks))
    d_model = int(sheaf_kwargs.pop("d_model", _infer_d_model(model, blocks[idx])))
    fp = next(blocks[idx].parameters(), None)
    dev = fp.device if fp is not None else torch.device("cpu")
    dt = fp.dtype if (fp is not None and fp.is_floating_point()) else torch.float32
    sheaf = CausalSheafLayer(d_model=d_model, **sheaf_kwargs).to(device=dev, dtype=dt)
    return _register_hook(model, block_path, blocks, idx, sheaf, freeze_base)


def save_augmented_adapter(handle: AttachedSheafHandle, adapter_dir: str | Path) -> Path:
    return handle.save(adapter_dir)


def load_augmented_model(
    model: nn.Module, adapter_dir: str | Path, freeze_base: bool = True
) -> AttachedSheafHandle:
    """Reload portable sidecar adapter onto `model` and verify base_sha256 & d_model integrity."""
    manifest = read_adapter_manifest(adapter_dir)
    blocks = _get_attr(model, manifest["block_path"])
    if not isinstance(blocks, nn.ModuleList):
        raise ValueError(f"Expected nn.ModuleList at '{manifest['block_path']}' on target model.")
    idx = int(manifest["block_index"])
    fp = next(blocks[idx].parameters(), None)
    loc = fp.device if fp is not None else "cpu"
    sheaf = CausalSheafLayer.from_checkpoint(Path(adapter_dir) / "causal_sheaf_adapter.pt", map_location=loc)
    if not sheaf.transition.verify_base_integrity() or manifest.get("base_sha256") != sheaf.transition.base_sha256:
        raise ValueError("Tampered sidecar: base_sha256 mismatch or failed base integrity check.")
    if int(manifest.get("d_model", -1)) != sheaf.d_model:
        raise ValueError(f"Manifest d_model={manifest.get('d_model')} != sheaf.d_model={sheaf.d_model}.")
    return _register_hook(model, str(manifest["block_path"]), blocks, idx, sheaf, freeze_base)
