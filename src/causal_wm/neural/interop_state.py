"""Zero-dependency parameter policy & mutable adaptation state snapshot/restore helpers."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from causal_wm.neural.sheaf_layer import CausalSheafLayer

_TRANSITION_KEYS = ("fast_a", "fast_b", "fast_bias", "scale")
_OUT_FAST_KEYS = ("out_fa", "out_fb", "out_fbias")


def phase2_cow_parameters(sheaf: CausalSheafLayer) -> tuple[nn.Parameter, ...]:
    """Return dormant Phase-2 CoW and output-fast parameters to shield from weight decay."""
    tr = sheaf.transition
    bias = sheaf.out_proj.bias
    head: tuple[nn.Parameter, ...] = (bias,) if bias is not None else ()
    return (*head, tr.fast_a, tr.fast_b, tr.fast_bias, tr.scale, sheaf.out_fa, sheaf.out_fb, sheaf.out_fbias)


def sheaf_gnco_param_policy(
    sheaf: CausalSheafLayer, freeze_phase2: bool = True
) -> dict[str, dict[str, Any]]:
    """Build per-parameter frozen & zero-weight-decay policy keyed by named_parameters()."""
    frozen_ids = {id(sheaf.transition.base_weight), id(sheaf.transition.base_bias)}
    if freeze_phase2:
        frozen_ids.update(id(p) for p in phase2_cow_parameters(sheaf))
    policy: dict[str, dict[str, Any]] = {}
    for name, param in sheaf.named_parameters():
        entry: dict[str, Any] = {}
        if id(param) in frozen_ids:
            entry["frozen"] = True
        no_decay = (
            name in {"gate", "transition.scale"}
            or name == "bias"
            or name.endswith(".bias")
            or name.endswith("bias")
            or param.ndim <= 1
            or "norm" in name.lower()
        )
        if no_decay:
            entry["weight_decay"] = 0.0
        if entry:
            policy[name] = entry
    return policy


def snapshot_adapt_state(sheaf: CausalSheafLayer) -> dict[str, Any]:
    """Clone all mutable adaptation weights, regime gate, and extra state on a sheaf layer."""
    bias = sheaf.out_proj.bias
    return {
        "transition": {k: getattr(sheaf.transition, k).detach().clone() for k in _TRANSITION_KEYS},
        "out_fast": {k: getattr(sheaf, k).detach().clone() for k in _OUT_FAST_KEYS},
        "out_proj_bias": None if bias is None else bias.detach().clone(),
        "regime_gate": sheaf.transition.regime_gate.snapshot(),
        "synthesizer": sheaf.synthesizer.get_extra_state(),
        "sheaf_extra": sheaf.get_extra_state(),
    }


def restore_adapt_state(sheaf: CausalSheafLayer, snap: dict[str, Any]) -> None:
    """Restore mutable adaptation state in-place, preserving each tensor's device and dtype."""
    with torch.no_grad():
        for k, src in snap["transition"].items():
            dst: torch.Tensor = getattr(sheaf.transition, k)
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        for k, src in snap["out_fast"].items():
            dst = getattr(sheaf, k)
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        if sheaf.out_proj.bias is not None and snap.get("out_proj_bias") is not None:
            dst_b = sheaf.out_proj.bias
            dst_b.copy_(snap["out_proj_bias"].to(device=dst_b.device, dtype=dst_b.dtype))
    sheaf.transition.regime_gate.restore(snap["regime_gate"])
    sheaf.synthesizer.set_extra_state(snap["synthesizer"])
    sheaf_extra = snap.get("sheaf_extra", {})
    if isinstance(sheaf_extra, dict) and sheaf_extra.get("idx") is None:
        sheaf._last_adapt_idx = None
    else:
        sheaf.set_extra_state(sheaf_extra)
