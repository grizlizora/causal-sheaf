"""Focused tests for Tikhonov full-rank rescue, Conformal ACI/HT & NIS Joseph."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from causal_wm.active_efe import CausalEfeProber
from causal_wm.conformal_aci import ess_matched_gamma, mse_optimal_e_clip
from causal_wm.contracts import Action, HypothesisSpec, Transition
from causal_wm.neural import CausalSheafLayer, CoWFastLinear, LatentConfounderSynthesizer, project_nullspace_grad
from causal_wm.pruner_sprt_treg import SprtTregPruner
from causal_wm.registry import WORLDS
from causal_wm.worlds.base import build_world_state


def test_tikhonov_rescues_full_rank_slot_adaptation() -> None:
    """Full-rank anchors (N_anc = 4*d_in) must adapt cleanly without gradient paralysis."""
    torch.manual_seed(2201)
    d_in = 16
    cow = CoWFastLinear(d_in, d_in, rank=4)
    ax = torch.randn(4 * d_in, d_in)
    sx = torch.randn(8, d_in)
    sy = cow(sx).detach() + 0.5 * sx
    g_proj = project_nullspace_grad(torch.randn(4, d_in), ax)
    assert float(g_proj.abs().max().item()) > 1e-6
    st_cow = cow.adapt_few_shot(sx, sy, anchor_x=ax, steps=40, anchor_tol=1e-4)
    assert st_cow["rolled_back"] is False
    assert float(st_cow["loss_after"]) < float(st_cow["loss_before"])
    assert float(st_cow["anchor_drift"]) <= 1e-4
    assert cow.verify_base_integrity()

    layer = CausalSheafLayer(d_model=16, n_slots=4, d_slot=8, fast_rank=4, synth_enabled=False)
    anc_h = torch.randn(4 * 8, 1, 16)
    sup_h = torch.randn(8, 1, 16)
    nxt_h = sup_h + 0.6 * torch.randn_like(sup_h)
    st_slot = layer.adapt_few_shot(sup_h, None, nxt_h, anchor_h=anc_h, steps=40, anchor_tol=1e-4, mode="slot")
    assert st_slot["rolled_back"] is False
    assert float(st_slot["loss_after"]) < float(st_slot["loss_before"])
    assert float(st_slot["anchor_drift"]) <= 1e-4
    assert layer.transition.verify_base_integrity()


class _RecordingInducer:
    def __init__(self) -> None:
        self.calls: int = 0

    def surgical_reinduce_node(
        self, hyps: tuple[HypothesisSpec, ...], slot: int, ctx: int, tr: Transition
    ) -> tuple[HypothesisSpec, ...]:
        del slot, ctx, tr
        self.calls += 1
        return tuple(replace(h, hyp_id=f"{h.hyp_id}_re{self.calls}") for h in hyps)


def _linear_hyp() -> HypothesisSpec:
    # 2 slots: delta_actuator on slot 0 predicts next[0] = prev[0] + action.value.
    return HypothesisSpec(
        hyp_id="h0", rule_kind="delta_actuator", parents=(0,), target_slot=1,
        params=(1.0, 0.0, 0.0, 0.0), log_posterior=0.0, code_length_nats=1.0,
    )


def test_scale_free_conformal_pruner_invariance() -> None:
    """Scale-free Conformal ACI detects shift at 0.01 & 100.0 with 0 stationary false alarms."""
    for scale in (0.01, 100.0):
        rng = np.random.default_rng(2202)
        hyps: tuple[HypothesisSpec, ...] = (_linear_hyp(),)
        support: list[Transition] = []
        for i in range(8):
            x0 = float(rng.normal(1.0, 0.15) * scale)
            av = float(0.2 * scale)
            noise = float(rng.normal(0.0, 0.005 * scale))
            s0 = build_world_state((x0, 0.0), context=0, step=i)
            s1 = build_world_state((x0 + av + noise, 0.0), context=0, step=i + 1)
            support.append(Transition(s0, Action("step", 0, av), s1, 0.0, False))
        pruner, inducer = SprtTregPruner(), _RecordingInducer()
        pruner.seed_from_support(hyps, tuple(support))
        # 10 stationary transitions across ctx=0 and ctx=1 -> 0 false re-inductions.
        for i in range(10):
            x0, av = float(rng.normal(1.0, 0.15) * scale), float(0.2 * scale)
            noise = float(rng.normal(0.0, 0.005 * scale))
            ctx = i % 2
            s0 = build_world_state((x0, 0.0), context=ctx, step=i)
            s1 = build_world_state((x0 + av + noise, 0.0), context=ctx, step=i + 1)
            tr = Transition(s0, Action("step", 0, av), s1, 0.0, False)
            hyps = pruner.handle_online_surprise(hyps, tr, inducer)
        assert inducer.calls == 0, f"False re-induction at scale={scale}"
        # Regime shift in ctx=1 -> must trigger surgical_reinduce_node at BOTH scales.
        for i in range(2):
            x0, av = float(1.0 * scale), float(0.2 * scale)
            s0 = build_world_state((x0, 0.0), context=1, step=20 + i)
            s1 = build_world_state((x0 + av + 0.5 * scale, 0.0), context=1, step=21 + i)
            tr = Transition(s0, Action("step", 0, av), s1, 0.0, False)
            hyps = pruner.handle_online_surprise(hyps, tr, inducer)
        assert inducer.calls >= 1, f"Missed shift at scale={scale}"


def test_ht_propensity_and_mse_optimal_e_clip() -> None:
    """Prober tracks propensity & HT clip; mse_optimal_e_clip beats static 0.05 on imbalance."""
    world = WORLDS.create("confounded_forge")
    batch = world.generate_episode(master_seed=9001, episode_id=0, support_shots=8)
    from causal_wm.inducer_mdl import MdlSuperpositionInducer

    hyps = MdlSuperpositionInducer().induce(batch)
    prober = CausalEfeProber()
    choice = prober.select_probe(hyps, (batch.eval_start,), batch.probe_actions)
    assert choice is not None
    assert 0.0 < prober.last_propensity <= 1.0
    c_star = prober.observe_probe_outcome(0.25)
    assert 1e-3 <= c_star <= 0.5 and np.isfinite(prober.ht_risk_est) and prober.ht_risk_est >= 0.0

    # Imbalanced propensities: rare p=0.005 items dominate variance at static c=0.05.
    rng = np.random.default_rng(2203)
    mse_opt, mse_static = [], []
    for _ in range(120):
        n = 40
        p = np.where(rng.random(n) < 0.2, 0.005, 0.5)
        obs = (rng.random(n) < p).astype(np.float64)
        ell = obs * (1.0 + rng.normal(0.0, 0.1, size=n))
        c = mse_optimal_e_clip(p, ell)
        est_opt = float(np.mean(ell / np.maximum(p, c)))
        est_static = float(np.mean(ell / np.maximum(p, 0.05)))
        mse_opt.append((est_opt - 1.0) ** 2)
        mse_static.append((est_static - 1.0) ** 2)
    assert float(np.mean(mse_opt)) < float(np.mean(mse_static))
    g_unif = ess_matched_gamma(np.ones(20))
    g_skew = ess_matched_gamma(np.array([100.0] + [1.0] * 19))
    assert 0.008 <= g_skew < g_unif <= 0.15


def test_nis_adaptive_joseph_prevents_variance_collapse() -> None:
    """High NIS inflates R_eff (bounded at 12x) so posterior variance resists collapse."""
    torch.manual_seed(2204)
    synth = LatentConfounderSynthesizer()
    u = torch.randn(10, 1, 1) * 3.0
    v = torch.tensor([[[1.0, 0.5, -0.3, 0.2], [0.8, -0.6, 0.4, -0.1]]])
    n_spawn, _ = synth.inspect_and_synthesize(u * v + 0.02 * torch.randn(10, 2, 4))
    assert n_spawn == 1
    prior = torch.full((2, 2), 0.25, dtype=torch.float32)
    p_base = synth.joseph_variance_update(prior, obs_noise_var=0.05)
    p_zero = synth.joseph_variance_update(prior, obs_noise_var=0.05, innovation_sq=torch.zeros_like(prior))
    p_high = synth.joseph_variance_update(prior, obs_noise_var=0.05, innovation_sq=torch.full_like(prior, 5.0))
    p_cap = synth.joseph_variance_update(prior, obs_noise_var=0.05, innovation_sq=torch.full_like(prior, 1e6))
    p_12x = synth.joseph_variance_update(prior, obs_noise_var=0.05 * 12.0)
    assert torch.allclose(p_zero, p_base, atol=1e-6)
    assert bool((p_high > p_base).all().item())
    assert torch.allclose(p_cap, p_12x, atol=1e-6)
