"""Offline pure-PyTorch interoperability regression tests for AttachedSheafHandle."""

from __future__ import annotations

import json
from typing import Any

import pytest
import torch
import torch.nn as nn

from causal_wm import attach_to_model
from causal_wm.neural.interop import phase2_cow_parameters


class _TupleBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return x + 0.1 * self.fc(self.norm(x)), None


class _MockTransformer(nn.Module):
    def __init__(self, d_model: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TupleBlock(d_model) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        layers = self.model.layers
        assert isinstance(layers, nn.ModuleList)
        for blk in layers:
            h, _ = blk(h)
        return h


def test_phase1_trainable_params_and_weight_decay_safety() -> None:
    """Trainable params include gate & backbone while shielding base weights and Phase-2 scale."""
    torch.manual_seed(101)
    model = _MockTransformer(d_model=16, n_layers=2)
    handle = attach_to_model(model, layer_idx=1, freeze_base=False, n_slots=4, d_slot=8, fast_rank=4)
    params = handle.trainable_parameters(include_backbone=True, freeze_phase2=True, init_gate=0.25)
    ids = {id(p) for p in params}
    assert abs(float(handle.sheaf.gate.item()) - 0.25) < 1e-6 and id(handle.sheaf.gate) in ids
    assert id(handle.sheaf.transition.base_weight) not in ids and len(params) == len(ids)
    assert all(id(p) not in ids for p in phase2_cow_parameters(handle.sheaf))
    sheaf_only = {id(p) for p in handle.trainable_parameters(include_backbone=False, freeze_phase2=True)}
    assert all(id(p) not in sheaf_only for p in model.parameters())

    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.1)
    x, target = torch.randn(4, 3, 16), torch.randn(4, 3, 16)
    for _ in range(5):
        opt.zero_grad()
        y = model(x)
        assert handle.last_output is not None
        torch.autograd.backward((y - target).pow(2).mean() + 0.05 * handle.last_output.anti_collapse_loss)
        opt.step()
    assert handle.verify_integrity() is True and float(handle.sheaf.transition.scale.item()) == 1.0
    handle.detach()


def test_monitor_parameters_prioritizes_gate_and_fast_dynamics() -> None:
    """Monitor parameter ordering puts gate and low-rank fast dynamics at head with zero dupes."""
    torch.manual_seed(102)
    model = _MockTransformer(d_model=16, n_layers=2)
    handle = attach_to_model(model, layer_idx=1, n_slots=4, d_slot=8, fast_rank=4)
    mon = handle.monitor_parameters()
    tr = handle.sheaf.transition
    expected_head = [handle.sheaf.gate, tr.fast_a, tr.fast_b, handle.sheaf.out_fa, handle.sheaf.out_fb]
    assert mon[:5] == expected_head and len({id(p) for p in mon}) == len(mon)
    flat_128 = torch.cat([p.detach().reshape(-1) for p in mon])[:128]
    assert flat_128.numel() == 128 and float(flat_128[0].item()) == float(handle.sheaf.gate.detach().item())
    handle.detach()


def test_fifo_hook_composition_do_mask_context_manager_and_post_adapt_calibration() -> None:
    """Verify FIFO downstream hook order, tuple/bf16 preservation, do_mask, calibration & detach."""
    torch.manual_seed(103)
    model = _MockTransformer(d_model=16, n_layers=2).eval()
    seen_downstream: list[tuple[torch.Tensor, Any]] = []

    def _downstream_hook(_mod: nn.Module, _inp: tuple[Any, ...], output: Any) -> Any:
        assert isinstance(output, tuple) and len(output) == 2
        seen_downstream.append((output[0].detach().clone(), output[1]))
        return output

    with attach_to_model(model, layer_idx=1, n_slots=8, d_slot=8, fast_rank=4) as handle:
        layers = model.model.layers
        assert isinstance(layers, nn.ModuleList)
        assert handle.layer_path == "model.layers.1" and handle.target_block is layers[1]
        tel0 = handle.runtime_telemetry()
        assert tel0["fail_potential_max"] == 0.0 and tel0["epistemic_var_mean"] == 0.0
        with torch.no_grad():
            handle.sheaf.gate.data.fill_(1.0)
            handle.sheaf.transition.fast_a.fill_(0.25)

        ds_hk = handle.target_block.register_forward_hook(_downstream_hook)
        try:
            x1, x2 = torch.randn(2, 3, 16), torch.randn(2, 3, 16)
            with torch.no_grad():
                _ = model(x1)
            assert handle.last_output is not None and len(seen_downstream) == 1
            assert torch.allclose(seen_downstream[-1][0], handle.last_output.hidden_states)
            assert seen_downstream[-1][1] is None

            # Verify bfloat16 tuple preservation through both hooks.
            with torch.no_grad():
                y_bf = model.to(dtype=torch.bfloat16)(x1.to(dtype=torch.bfloat16))
            assert y_bf.dtype == torch.bfloat16 and seen_downstream[-1][0].dtype == torch.bfloat16
            model.to(dtype=torch.float32)

            # Non-vacuous do_mask & invariant_mask forwarding through the hook.
            with torch.no_grad():
                y_base = model(x1)
                handle.do_mask = torch.ones(8)
                y_do = model(x1)
                handle.do_mask, handle.invariant_mask = None, torch.tensor([1.0] + [0.0] * 7)
                y_inv = model(x1)
                handle.invariant_mask = None
            assert torch.isfinite(y_do).all() and float((y_do - y_base).abs().max().item()) > 1e-6
            assert float((y_inv - y_base).abs().max().item()) > 1e-6

            # Post-adaptation calibration capture (last_token_only True/False, empty & error cleanup).
            with torch.no_grad():
                y1, y2 = model(x1), model(x2)
            cal = handle.collect_post_adapt_activations(model, [x1, x2], last_token_only=True)
            assert cal.shape == (4, 16) and cal.dtype == torch.float32 and torch.isfinite(cal).all()
            assert torch.allclose(cal, torch.cat((y1[:, -1, :], y2[:, -1, :]), dim=0), atol=1e-5)
            assert handle.collect_post_adapt_activations(model, [x1, x2], last_token_only=False).shape == (12, 16)
            with pytest.raises(ValueError):
                handle.collect_post_adapt_activations(model, [])
            n_hk = len(handle.target_block._forward_hooks)
            with pytest.raises(RuntimeError):
                handle.collect_post_adapt_activations(lambda _x: (_ for _ in ()).throw(RuntimeError("boom")), [x1])
            assert len(handle.target_block._forward_hooks) == n_hk

            tel = handle.runtime_telemetry()
            assert set(tel.keys()) == {"base_integrity_ok", "gate_value", "spawned_confounders",
                                       "fail_potential_max", "epistemic_var_mean"}
            assert tel["base_integrity_ok"] is True and json.dumps(tel)
        finally:
            ds_hk.remove()
    assert isinstance(model.model.layers, nn.ModuleList) and len(model.model.layers[1]._forward_hooks) == 0
