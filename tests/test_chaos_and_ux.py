"""Chaos edge cases & PyTorch UX regression tests."""

from __future__ import annotations

import torch
import torch.nn as nn

from causal_wm import CausalSheafLayer, attach_to_model
from causal_wm.contracts import Action, HypothesisSpec, Transition
from causal_wm.inducer_mdl import MdlSuperpositionInducer
from causal_wm.multivector import pga_normalize
from causal_wm.planner_tropical import TropicalGovernorPlanner
from causal_wm.pruner_sprt_treg import SprtTregPruner
from causal_wm.worlds.base import build_world_state


def test_chaos_motors_2d_forward_nograd_bf16_and_extreme_scales() -> None:
    """Degenerate motors -> identity, 2D [B,D] forward, mode='hidden' in no_grad/bf16, 1e6/1e-6."""
    for bad_m in ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0], [1e6, 1e6, 0.0, 0.0], [1e-6, 1e-6, 0.0, 0.0]):
        u = pga_normalize(torch.tensor(bad_m, dtype=torch.float32))
        assert torch.isfinite(u).all() and abs(float(torch.hypot(u[0], u[1]).item()) - 1.0) < 1e-5
    assert torch.allclose(pga_normalize(torch.tensor([0.0, 0.0, 1.0, 1.0])), torch.tensor([1.0, 0.0, 0.0, 0.0]))

    torch.manual_seed(77)
    layer = CausalSheafLayer(d_model=16, n_slots=4, d_slot=16, fast_rank=4, k_min=2, k_max=4)
    out_2d = layer(torch.randn(3, 16), compute_losses=False)
    assert out_2d.hidden_states.shape == (3, 16) and torch.isfinite(out_2d.hidden_states).all()
    for scale in (1e6, 1e-6):
        o_sc = layer(torch.randn(2, 2, 16) * scale, compute_losses=False)
        assert torch.isfinite(o_sc.hidden_states).all()

    layer_bf = CausalSheafLayer(d_model=12, n_slots=2, d_slot=12, fast_rank=4, k_min=2, k_max=2).to(torch.bfloat16)
    with torch.no_grad():
        layer_bf.gate.fill_(1.0)
        h_s = torch.randn(6, 2, 12, dtype=torch.bfloat16)
        st = layer_bf.eval().adapt_few_shot(h_s, None, h_s + 0.1, anchor_h=h_s[:2], steps=6, mode="hidden")
    assert st["base_sha256_ok"] is True and torch.isfinite(layer_bf.transition.fast_a).all()
    # Calling mode='slot' afterwards must reset any active regime_gate from mode='hidden'.
    layer_bf.transition.regime_gate.active.fill_(True)
    layer_bf.adapt_few_shot(h_s, None, h_s + 0.05, steps=2, mode="slot")
    assert bool(layer_bf.transition.regime_gate.active.item()) is False


def test_core_and_attach_ux_bug_fixes() -> None:
    """Verify attach eval/dtype sync, all-anchored planner fallback, deduplicated probe_xy & empty slots."""
    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(16, 16), nn.Linear(16, 16)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for blk in self.layers:
                x = blk(x)
            return x

    model = _ToyModel().train()
    handle = attach_to_model(model, layer_idx=0)
    model.eval()
    model.to(dtype=torch.bfloat16)
    y = model(torch.randn(2, 3, 16, dtype=torch.bfloat16))
    assert y.dtype == torch.bfloat16 and not handle.sheaf.training and handle.sheaf.gate.dtype == torch.bfloat16
    handle.detach()

    # Planner must never crash even if every action is in _cow_anchors.
    planner = TropicalGovernorPlanner(use_fail_barrier=True)
    s0 = build_world_state((0.0, 0.0), 0, 0, include_slots=False)
    act = Action("step", 0, 1.0)
    planner._cow_anchors.add(planner._anchor_key(s0, act))
    h_lin = HypothesisSpec("h0", "linear_causal", (0,), 1, (1.0, 0.0), 0.0, 0.0)
    res = planner.plan((h_lin,), s0, (act,), max_horizon=4)
    assert res.actions == (act,)

    # Inducer must append probe_xy once across competing hypotheses & guard surgical_reinductions.
    ind = MdlSuperpositionInducer()
    s1 = build_world_state((1.0, 2.0), 0, 1, include_slots=False)
    tr = Transition(s0, Action("do", 0, 1.0), s1, 0.0, False)
    hyps = (h_lin, HypothesisSpec("h1", "linear_causal", (0,), 1, (0.5, 0.0), 0.0, 0.0))
    ind.refine_with_probe(hyps, tr)
    assert len(ind._probe_xy[0]) == 1
    ind.surgical_reinduce_node(hyps, 0, 0, Transition(s0, Action("do", 0, 0.0), s1, 0.0, False))
    assert ind.surgical_reinductions == 0

    # Pruner handles empty slots safely without IndexError.
    pruner = SprtTregPruner()
    out_h = pruner.handle_online_surprise(hyps, tr)
    assert len(out_h) == 2


def test_adaptive_coreset_growth_checkpoint_and_fp16() -> None:
    """Adaptive coreset compresses dense clusters, grows >64 on 80 clusters, round-trips & fp16 0-drift."""
    from causal_wm.neural import ImmuneRegimeGate

    torch.manual_seed(21)
    # 1. Compression on 2 tight dense clusters (N=200 -> <32 prototypes).
    c1 = torch.randn(100, 16) * 0.08
    c2 = torch.randn(100, 16) * 0.08 + 6.0
    anc_dense = torch.cat((c1, c2), dim=0)
    sup_dense = torch.randn(12, 16) * 0.1 - 6.0
    gate_c = ImmuneRegimeGate(d_in=16)
    assert gate_c.fit_self_boundary(anc_dense, sup_dense) is True
    assert 2 <= int(gate_c.n_anc.item()) < 32
    assert float(gate_c.alpha(anc_dense).max().item()) == 0.0

    # 2. Auto-growth past 64 on 80 distinct well-separated anchor clusters (N=160).
    centers = torch.zeros(80, 80)
    centers.fill_diagonal_(10.0)
    anc_80 = torch.cat((centers + torch.randn(80, 80) * 0.05, centers + torch.randn(80, 80) * 0.05), dim=0)
    sup_80 = torch.randn(12, 80) * 0.05 - 2.0
    gate_g = ImmuneRegimeGate(d_in=80)
    assert gate_g.fit_self_boundary(anc_80, sup_80) is True
    assert int(gate_g.n_anc.item()) > 64
    assert float(gate_g.alpha(anc_80).max().item()) == 0.0

    # 3. Seamless state_dict round-trip into a fresh ImmuneRegimeGate(80) + restore after reset.
    sd = gate_g.state_dict()
    snap = gate_g.snapshot()
    fresh = ImmuneRegimeGate(d_in=80)
    fresh.load_state_dict(sd)
    probe = torch.randn(20, 80) * 2.0
    assert torch.equal(fresh.alpha(probe), gate_g.alpha(probe))
    gate_g.reset()
    gate_g.restore(snap)
    assert torch.equal(gate_g.alpha(probe), fresh.alpha(probe))

    # 4. Exact fp16 zero-drift across N=200 anchors.
    gate_fp16 = ImmuneRegimeGate(d_in=16).to(torch.float16)
    anc_16 = anc_dense.to(torch.float16)
    sup_16 = sup_dense.to(torch.float16)
    assert gate_fp16.fit_self_boundary(anc_16, sup_16) is True
    assert float(gate_fp16.alpha(anc_16).max().item()) == 0.0
