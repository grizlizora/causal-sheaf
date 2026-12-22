"""Universal 1-line PyTorch/HF model attachment + portable sidecar save/load."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle

from causal_wm.neural import discovery, interop
from causal_wm.neural.checkpoint import extract_block_hidden, read_adapter_manifest, write_adapter_sidecar
from causal_wm.neural.sheaf_layer import CausalSheafLayer, SheafLayerOutput


@dataclass
class AttachedSheafHandle:
    """Live attachment handle returned by attach_to_model() with interop helpers."""

    model: nn.Module
    sheaf: CausalSheafLayer
    block_path: str
    block_index: int
    hook_handle: RemovableHandle
    last_output: SheafLayerOutput | None = None
    do_mask: torch.Tensor | None = None
    invariant_mask: torch.Tensor | None = None

    @property
    def layer_path(self) -> str: return f"{self.block_path}.{self.block_index}"

    @property
    def target_block(self) -> nn.Module:
        blocks = discovery.get_nested_attr(self.model, self.block_path)
        if not isinstance(blocks, nn.ModuleList):
            raise ValueError(f"Expected nn.ModuleList at '{self.block_path}' on target model.")
        return blocks[self.block_index]

    def __enter__(self) -> AttachedSheafHandle: return self
    def __exit__(self, *_a: Any) -> None: self.detach()
    def detach(self) -> None: self.hook_handle.remove()
    def save(self, adapter_dir: str | Path) -> Path:
        return write_adapter_sidecar(self.sheaf, self.block_path, self.block_index, adapter_dir)
    def verify_integrity(self) -> bool: return bool(self.sheaf.transition.verify_base_integrity())
    def monitor_parameters(self) -> list[nn.Parameter]: return interop.ordered_monitor_parameters(self.sheaf)
    def runtime_telemetry(self) -> dict[str, float | int | bool]:
        return interop.sheaf_runtime_telemetry(self.sheaf, self.last_output)
    def gnco_param_policy(self, freeze_phase2: bool = True) -> dict[str, dict[str, Any]]:
        return interop.sheaf_gnco_param_policy(self.sheaf, freeze_phase2)
    def snapshot_state(self) -> dict[str, Any]: return interop.snapshot_adapt_state(self.sheaf)
    def restore_state(self, snap: dict[str, Any]) -> None: interop.restore_adapt_state(self.sheaf, snap)

    def trainable_parameters(
        self, include_backbone: bool = False, freeze_phase2: bool = True, init_gate: float | None = None
    ) -> list[nn.Parameter]:
        return interop.collect_trainable_parameters(
            self.model, self.sheaf, include_backbone, freeze_phase2, init_gate)

    def collect_post_adapt_activations(
        self, forward_fn: Callable[[Any], Any], inputs_list: Sequence[Any], last_token_only: bool = False
    ) -> torch.Tensor:
        return interop.collect_block_activations(self.target_block, forward_fn, inputs_list, last_token_only)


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
        h_ref = box[0]
        dm, im = (None, None) if h_ref is None else (h_ref.do_mask, h_ref.invariant_mask)
        out = sheaf(h, do_mask=dm, invariant_mask=im)
        if h_ref is not None:
            h_ref.last_output = out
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
    block_path, blocks = discovery.discover_block_list(model)
    idx = (len(blocks) // 2) if layer_idx is None else (layer_idx % len(blocks))
    d_model = int(sheaf_kwargs.pop("d_model", discovery.infer_d_model(model, blocks[idx])))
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
    blocks = discovery.get_nested_attr(model, manifest["block_path"])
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
