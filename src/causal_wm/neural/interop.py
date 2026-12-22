"""Pure-PyTorch interoperability helpers for optimizers, monitors, and downstream hooks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn

from causal_wm.neural.checkpoint import extract_block_hidden
from causal_wm.neural.interop_state import (
    phase2_cow_parameters,
    restore_adapt_state,
    sheaf_gnco_param_policy,
    snapshot_adapt_state,
)
from causal_wm.neural.sheaf_layer import CausalSheafLayer, SheafLayerOutput

__all__ = [
    "collect_block_activations",
    "collect_trainable_parameters",
    "ordered_monitor_parameters",
    "phase2_cow_parameters",
    "restore_adapt_state",
    "sheaf_gnco_param_policy",
    "sheaf_runtime_telemetry",
    "snapshot_adapt_state",
]


def collect_trainable_parameters(
    model: nn.Module, sheaf: CausalSheafLayer, include_backbone: bool = False,
    freeze_phase2: bool = True, init_gate: float | None = None,
) -> list[nn.Parameter]:
    """Collect deduplicated trainable parameters across attached sheaf and optional backbone."""
    if init_gate is not None:
        with torch.no_grad():
            sheaf.gate.data.fill_(float(init_gate))
    if freeze_phase2:
        for p in phase2_cow_parameters(sheaf):
            p.requires_grad = False
    seen: set[int] = set()
    out: list[nn.Parameter] = []
    sources = (sheaf.parameters(), model.parameters()) if include_backbone else (sheaf.parameters(),)
    for src in sources:
        for p in src:
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


def ordered_monitor_parameters(sheaf: CausalSheafLayer) -> list[nn.Parameter]:
    """Return sheaf parameters with gate and low-rank fast dynamics prioritized first."""
    tr = sheaf.transition
    priority = (sheaf.gate, tr.fast_a, tr.fast_b, sheaf.out_fa, sheaf.out_fb)
    seen: set[int] = set()
    out: list[nn.Parameter] = []
    for p in (*priority, *sheaf.parameters()):
        if id(p) not in seen:
            seen.add(id(p))
            out.append(p)
    return out


def sheaf_runtime_telemetry(
    sheaf: CausalSheafLayer, last_output: SheafLayerOutput | None
) -> dict[str, float | int | bool]:
    """Return JSON-serializable runtime integrity and causal-state telemetry."""
    return {
        "base_integrity_ok": bool(sheaf.transition.verify_base_integrity()),
        "gate_value": float(sheaf.gate.detach().float().item()),
        "spawned_confounders": int(sheaf.synthesizer.spawned_count),
        "fail_potential_max": (
            0.0 if last_output is None else float(last_output.fail_potential.detach().float().max().item())
        ),
        "epistemic_var_mean": (
            0.0 if last_output is None else float(last_output.epistemic_var.detach().float().mean().item())
        ),
    }


def collect_block_activations(
    target_block: nn.Module, forward_fn: Callable[[Any], Any],
    inputs_list: Sequence[Any], last_token_only: bool = False,
) -> torch.Tensor:
    """Capture post-hook block activations as FP32 CPU [N, D] tensor in FIFO hook order."""
    captured: list[torch.Tensor] = []

    def _cap(_mod: nn.Module, _inp: tuple[Any, ...], output: Any) -> None:
        h, _ = extract_block_hidden(output)
        if h is None:
            return
        t = h.detach().float().cpu()
        if t.ndim >= 3:
            t = t[:, -1, :] if last_token_only else t.reshape(-1, t.shape[-1])
        elif t.ndim == 1:
            t = t.unsqueeze(0)
        captured.append(t)

    hk = target_block.register_forward_hook(_cap)
    try:
        with torch.no_grad():
            for inp in inputs_list:
                forward_fn(inp)
    finally:
        hk.remove()
    if not captured:
        raise ValueError("No block activations were captured during forward passes.")
    return torch.cat(captured, dim=0)
