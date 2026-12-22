"""Chaos edge cases, NaN/Inf/fp16/gate=0 hardening & out_fast regression tests."""

from __future__ import annotations

import torch
import torch.nn as nn

from causal_wm import CausalSheafLayer, attach_to_model
from causal_wm.conformal_aci import ScaleFreeConformalMonitor
from causal_wm.contracts import Action, HypothesisSpec, Transition
from causal_wm.inducer_mdl import MdlSuperpositionInducer
from causal_wm.multivector import pga_normalize
from causal_wm.neural import ImmuneRegimeGate
from causal_wm.planner_tropical import TropicalGovernorPlanner
from causal_wm.pruner_sprt_treg import SprtTregPruner
from causal_wm.worlds.base import build_world_state


def test_chaos_motors_2d_forward_nograd_bf16_and_extreme_scales() -> None:
    """Degenerate/NaN motors -> identity, 2D [B,D] forward, mode='hidden' in no_grad/bf16, 1e6/1e-6."""
    ident = torch.tensor([1.0, 0.0, 0.0, 0.0])
    for bad_m in ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0], [1e6, 1e6, 0.0, 0.0], [1e-6, 1e-6, 0.0, 0.0]):
        u = pga_normalize(torch.tensor(bad_m, dtype=torch.float32))
        assert torch.isfinite(u).all() and abs(float(torch.hypot(u[0], u[1]).item()) - 1.0) < 1e-5
    for bad_m in ([0.0, 0.0, 1.0, 1.0], [float("nan"), 0.0, 1.0, 0.0], [float("inf"), 1.0, 0.0, 0.0]):
        assert torch.allclose(pga_normalize(torch.tensor(bad_m)), ident)

    torch.manual_seed(77)
    layer = CausalSheafLayer(d_model=16, n_slots=4, d_slot=16, fast_rank=4, k_min=2, k_max=4)
    out_2d = layer(torch.randn(3, 16), compute_losses=False)
    assert out_2d.hidden_states.shape == (3, 16) and torch.isfinite(out_2d.hidden_states).all()
    for scale in (1e6, 1e-6):
        assert torch.isfinite(layer(torch.randn(2, 2, 16) * scale, compute_losses=False).hidden_states).all()

    layer_bf = CausalSheafLayer(d_model=12, n_slots=2, d_slot=12, fast_rank=4, k_min=2, k_max=2).to(torch.bfloat16)
    with torch.no_grad():
        layer_bf.gate.fill_(1.0)
        h_s = torch.randn(6, 2, 12, dtype=torch.bfloat16)
        st = layer_bf.eval().adapt_few_shot(h_s, None, h_s + 0.1, anchor_h=h_s[:2], steps=6, mode="hidden")
    assert st["base_sha256_ok"] is True and torch.isfinite(layer_bf.transition.fast_a).all()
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

    planner = TropicalGovernorPlanner(use_fail_barrier=True)
    s0 = build_world_state((0.0, 0.0), 0, 0, include_slots=False)
    act = Action("step", 0, 1.0)
    planner._cow_anchors.add(planner._anchor_key(s0, act))
    h_lin = HypothesisSpec("h0", "linear_causal", (0,), 1, (1.0, 0.0), 0.0, 0.0)
    assert planner.plan((h_lin,), s0, (act,), max_horizon=4).actions == (act,)

    ind, s1 = MdlSuperpositionInducer(), build_world_state((1.0, 2.0), 0, 1, include_slots=False)
    tr = Transition(s0, Action("do", 0, 1.0), s1, 0.0, False)
    hyps = (h_lin, HypothesisSpec("h1", "linear_causal", (0,), 1, (0.5, 0.0), 0.0, 0.0))
    ind.refine_with_probe(hyps, tr)
    assert len(ind._probe_xy[0]) == 1
    ind.surgical_reinduce_node(hyps, 0, 0, Transition(s0, Action("do", 0, 0.0), s1, 0.0, False))
    assert ind.surgical_reinductions == 0
    assert len(SprtTregPruner().handle_online_surprise(hyps, tr)) == 2


def test_adaptive_coreset_growth_checkpoint_and_fp16() -> None:
    """Adaptive coreset compresses dense clusters, grows >64 on 80 clusters, round-trips & fp16 0-drift."""
    torch.manual_seed(21)
    anc_dense = torch.cat((torch.randn(100, 16) * 0.08, torch.randn(100, 16) * 0.08 + 6.0), dim=0)
    sup_dense = torch.randn(12, 16) * 0.1 - 6.0
    gate_c = ImmuneRegimeGate(d_in=16)
    assert gate_c.fit_self_boundary(anc_dense, sup_dense) and 2 <= int(gate_c.n_anc.item()) < 32
    assert float(gate_c.alpha(anc_dense).max().item()) == 0.0

    centers = torch.zeros(80, 80)
    centers.fill_diagonal_(10.0)
    anc_80 = torch.cat((centers + torch.randn(80, 80) * 0.05, centers + torch.randn(80, 80) * 0.05), dim=0)
    sup_80 = torch.randn(12, 80) * 0.05 - 2.0
    gate_g = ImmuneRegimeGate(d_in=80)
    assert gate_g.fit_self_boundary(anc_80, sup_80) and int(gate_g.n_anc.item()) > 64
    assert float(gate_g.alpha(anc_80).max().item()) == 0.0

    sd, snap, fresh = gate_g.state_dict(), gate_g.snapshot(), ImmuneRegimeGate(d_in=80)
    probe = torch.randn(20, 80) * 2.0
    fresh.load_state_dict(sd)
    assert torch.equal(fresh.alpha(probe), gate_g.alpha(probe))
    gate_g.reset()
    gate_g.restore(snap)
    assert torch.equal(gate_g.alpha(probe), fresh.alpha(probe))

    gate_fp16 = ImmuneRegimeGate(d_in=16).to(torch.float16)
    assert gate_fp16.fit_self_boundary(anc_dense.half(), sup_dense.half())
    assert float(gate_fp16.alpha(anc_dense.half()).max().item()) == 0.0


def test_fix26_nan_chaos_fp16_gate0_and_out_fast() -> None:
    """NaN rollback in slot/conformal, fp16 end-to-end, fail-closed gate=0 & gated out_fast."""
    torch.manual_seed(26)
    mon = ScaleFreeConformalMonitor()
    mon.seed_slot(0, [0.01, 0.02, 0.015, 0.025], 1.0)
    n0 = len(mon._res[0])
    assert mon.update(0, float("nan")) == (True, 0.0) and mon.update(0, float("inf")) == (True, 0.0)
    assert len(mon._res[0]) == n0

    layer = CausalSheafLayer(d_model=24, n_slots=4, d_slot=16, fast_rank=8, k_min=2, k_max=4)
    anc = torch.randn(12, 1, 24) * 0.3
    sup = torch.randn(8, 1, 24) * 0.3 + 4.0
    nxt = sup + 1.5 * torch.roll(sup, shifts=1, dims=-1)
    # 1) NaN target in mode='slot' rolls back cleanly without raising RuntimeError.
    bad = nxt.clone()
    bad[0, 0, 0] = float("nan")
    assert layer.adapt_few_shot(sup, None, bad, anchor_h=anc, steps=5, mode="slot")["rolled_back"] is True
    # 2) Fail-closed gate==0.0 in mode='hidden'.
    st0 = layer.eval().adapt_few_shot(sup, None, nxt, anchor_h=anc, steps=5, mode="hidden")
    assert st0["rolled_back"] is True and st0["loss_after"] == st0["loss_before"]
    # 3) Gated out_fast cuts MSE sharply at exact 0.00e+00 anchor drift when gate_active=True.
    with torch.no_grad():
        layer.gate.fill_(1.0); layer.out_proj.bias.zero_(); layer.biv_q.weight.zero_()  # noqa: E702
    st_ok = layer.adapt_few_shot(sup, None, nxt, anchor_h=anc, steps=60, anchor_tol=1e-4, mode="hidden")
    assert st_ok["rolled_back"] is False and st_ok["gate_active"] is True
    assert float(st_ok["loss_after"]) < 0.25 * float(st_ok["loss_before"])
    assert float(st_ok["anchor_drift"]) == 0.0 and float(layer.out_fa.detach().abs().max()) > 0.0
    assert layer.transition.verify_base_integrity()
    # 4) End-to-end CausalSheafLayer in float16 forward + adapt_few_shot.
    l16 = CausalSheafLayer(d_model=16, n_slots=4, d_slot=16, fast_rank=4, k_min=2, k_max=4).half()
    with torch.no_grad():
        l16.gate.fill_(1.0)
    h16 = torch.randn(6, 2, 16, dtype=torch.float16)
    o16 = l16.eval()(h16, compute_losses=False)
    st16 = l16.adapt_few_shot(h16, None, h16 + 0.1, anchor_h=h16[:2], steps=5, mode="hidden")
    assert torch.isfinite(o16.hidden_states).all() and st16["base_sha256_ok"] is True
