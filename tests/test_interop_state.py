"""Offline pure-PyTorch regression tests for snapshot/restore state & param policy."""

from __future__ import annotations

import torch
import torch.nn as nn

from causal_wm import attach_to_model


class _MiniBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return x + 0.1 * self.fc(self.norm(x)), None


class _MiniTransformer(nn.Module):
    def __init__(self, d_model: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_MiniBlock(d_model) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        layers = self.model.layers
        assert isinstance(layers, nn.ModuleList)
        for blk in layers:
            h, _ = blk(h)
        return h


def test_snapshot_and_restore_adapt_state_roundtrip() -> None:
    """Snapshot/restore round-trips all mutable weights, regime gate, synth & extra state in bf16."""
    torch.manual_seed(104)
    model = _MiniTransformer(d_model=16, n_layers=2).to(dtype=torch.bfloat16)
    with attach_to_model(model, layer_idx=1, n_slots=4, d_slot=8, fast_rank=4) as handle:
        sh, tr = handle.sheaf, handle.sheaf.transition
        snap = handle.snapshot_state()
        assert sh.out_proj.bias is not None
        orig = {
            "fast_a": tr.fast_a.detach().clone(),
            "fast_b": tr.fast_b.detach().clone(),
            "fast_bias": tr.fast_bias.detach().clone(),
            "scale": tr.scale.detach().clone(),
            "out_fa": sh.out_fa.detach().clone(),
            "out_fb": sh.out_fb.detach().clone(),
            "out_fbias": sh.out_fbias.detach().clone(),
            "out_proj_bias": sh.out_proj.bias.detach().clone(),
        }
        with torch.no_grad():
            tr.fast_a.fill_(3.0)
            tr.fast_b.fill_(-1.5)
            tr.fast_bias.fill_(2.25)
            tr.scale.fill_(5.0)
            sh.out_fa.fill_(-2.0)
            sh.out_fb.fill_(4.0)
            sh.out_fbias.fill_(-0.75)
            sh.out_proj.bias.fill_(1.5)
            tr.regime_gate.active.fill_(True)
        sh.set_extra_state({"idx": torch.tensor([0, 1])})
        sh.synthesizer.set_extra_state({"l": [torch.ones(8)], "w": [torch.ones(4)], "i": [torch.arange(4)]})
        assert sh.synthesizer.spawned_count == 1 and sh.get_extra_state()["idx"] is not None
        handle.restore_state(snap)
        restored = {
            "fast_a": tr.fast_a,
            "fast_b": tr.fast_b,
            "fast_bias": tr.fast_bias,
            "scale": tr.scale,
            "out_fa": sh.out_fa,
            "out_fb": sh.out_fb,
            "out_fbias": sh.out_fbias,
            "out_proj_bias": sh.out_proj.bias,
        }
        for name, ref in orig.items():
            cur = restored[name]
            assert torch.equal(cur, ref), f"mismatch on {name}"
            assert cur.dtype == torch.bfloat16 and cur.device == ref.device
        assert not bool(tr.regime_gate.active.item()) and sh.get_extra_state()["idx"] is None
        assert sh.synthesizer.spawned_count == 0 and handle.verify_integrity() is True
        sh.set_extra_state({"idx": torch.tensor([0])})
        assert sh.get_extra_state()["idx"] is not None
        sh.set_extra_state({"idx": None})
        assert sh.get_extra_state()["idx"] is None


def test_gnco_param_policy_keys_frozen_and_zero_decay() -> None:
    """Param policy keys match named_parameters(), freeze base/Phase-2 & zero-decay 1D/bias/scale."""
    model = _MiniTransformer(d_model=16, n_layers=2)
    with attach_to_model(model, layer_idx=1, n_slots=4, d_slot=8, fast_rank=4) as handle:
        named = dict(handle.sheaf.named_parameters())
        pol, pol_open = handle.gnco_param_policy(freeze_phase2=True), handle.gnco_param_policy(freeze_phase2=False)
        assert set(pol.keys()) <= set(named.keys())
        assert pol["transition.base_weight"]["frozen"] is True and pol["transition.base_bias"]["frozen"] is True
        assert pol["transition.scale"]["frozen"] is True and pol["out_proj.bias"]["frozen"] is True
        assert pol_open["transition.scale"].get("frozen", False) is False
        assert pol["gate"]["weight_decay"] == 0.0 and pol["transition.scale"]["weight_decay"] == 0.0
        assert all(pol[n]["weight_decay"] == 0.0 for n, p in named.items() if p.ndim <= 1 or n.endswith("bias"))
        assert handle.sheaf.gnco_param_policy(freeze_phase2=True) == pol
        assert handle.sheaf.gnco_param_policy(freeze_phase2=False) == pol_open
