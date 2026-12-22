"""Live wiring, non-cosmetic consumption & custom-plugin registry swap tests."""

from __future__ import annotations

import pytest
import torch

import causal_wm.causal_graph as causal_graph
import causal_wm.mechanism_sim as mech_sim
from causal_wm import GOVERNORS, INDUCERS, PLANNERS, PRUNERS, WORLDS
from causal_wm.active_efe import CausalEfeProber
from causal_wm.agent import CausalSheafAgent
from causal_wm.contracts import Action, HypothesisSpec, PlanResult, Transition, WorldState
from causal_wm.hopfield_memory import ModernHopfieldMemory
from causal_wm.multivector import do_surgery as real_do_surgery
from causal_wm.multivector import make_causal_bivector as real_make_bivector
from causal_wm.planner_tropical import TropicalGovernorPlanner
from causal_wm.worlds.base import build_world_state


def test_multivector_do_surgery_sig_and_live_bivector_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify do_surgery, sig mask & direct reading of state.bivector control EFE behavior."""
    calls = {"do_surgery": 0, "make_bivector": 0}

    def _spy_do(
        adj: torch.Tensor, sig: torch.Tensor, target: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        calls["do_surgery"] += 1
        return real_do_surgery(adj, sig, target)

    def _spy_biv(weights: torch.Tensor) -> torch.Tensor:
        calls["make_bivector"] += 1
        return real_make_bivector(weights)

    monkeypatch.setattr(mech_sim, "do_surgery", _spy_do)
    monkeypatch.setattr(causal_graph, "do_surgery", _spy_do)
    monkeypatch.setattr(causal_graph, "make_causal_bivector", _spy_biv)

    world = WORLDS.create("confounded_forge")
    batch = world.generate_episode(master_seed=123, episode_id=0, support_shots=8)
    agent = CausalSheafAgent()
    agent.fit(batch, lambda s, a: world.step(s, a))
    assert calls["do_surgery"] > 0 and calls["make_bivector"] > 0
    assert agent.active_bivector is not None and agent.belief_state is not None
    assert torch.allclose(agent.active_bivector, -agent.active_bivector.T, atol=1e-6)
    assert agent._prober.last_sig_mask is not None and 0.0 in agent._prober.last_sig_mask

    # Prove active_efe directly reads state.bivector: zeroing the slot's bivector row kills MI.
    hyps = agent._inducer.induce(batch)
    parent = hyps[0].parents[0]
    probe_act = Action("do", parent, 1.2)
    biv_on = agent.active_bivector.clone()
    biv_off = biv_on.clone()
    biv_off[parent, :] = 0.0
    biv_off[:, parent] = 0.0
    biv_off[(parent + 1) % 3, batch.target_slot] = 1.0  # keep non-zero matrix norm
    s_on = build_world_state(batch.eval_start.features, 0, 0, bivector=biv_on)
    s_off = build_world_state(batch.eval_start.features, 0, 0, bivector=biv_off)
    mi_on, _, _ = agent._prober.evaluate_probe(hyps, s_on, probe_act)
    mi_off, _, _ = agent._prober.evaluate_probe(hyps, s_off, probe_act)
    assert mi_on > 0.1 and mi_off == 0.0


def test_live_tropical_potential_channels_and_rollout_tie_break() -> None:
    """Verify planner populates & reads BOTH tropical_potential[0..1] and _rollout_general order invariance."""
    world = WORLDS.create("fault_line_shift")
    batch = world.generate_episode(master_seed=9001, episode_id=0, support_shots=8)
    ag = CausalSheafAgent()
    ag.fit(batch, lambda s, a: world.step(s, a))
    acts = world.available_actions(batch.eval_start)
    _ = ag.act(batch.eval_start, acts)
    assert ag.belief_state is not None
    # Planner populated non-zero phi_goal; single-hypothesis epistemic uncertainty is exact 0.0.
    assert any(abs(float(s.tropical_potential[0].item())) > 1e-4 for s in ag.belief_state.slots)
    assert all(float(s.epistemic_state[0].item()) == 0.0 for s in ag.belief_state.slots)
    assert float(causal_graph.compute_epistemic_tensor(ag.hypotheses * 2, 4)[:, 0].mean().item()) > 0.1

    # Independently verify planner reads BOTH tropical_potential[0] (phi_goal) and [1] (phi_fail).
    planner = TropicalGovernorPlanner(use_fail_barrier=True)
    t_base, t_goal, t_fail = torch.zeros((4, 2)), torch.zeros((4, 2)), torch.zeros((4, 2))
    t_goal[:, 0] = 2.0
    s_base = build_world_state(batch.eval_start.features, 0, 0, tropical=t_base)
    s_goal = build_world_state(batch.eval_start.features, 0, 0, tropical=t_goal)
    p_base = planner.plan(ag.hypotheses, s_base, acts, batch.max_horizon)
    t_fail[p_base.actions[0].target_slot, 1] = 1.0
    s_fail = build_world_state(batch.eval_start.features, 0, 0, tropical=t_fail)
    p_goal = planner.plan(ag.hypotheses, s_goal, acts, batch.max_horizon)
    p_fail = planner.plan(ag.hypotheses, s_fail, acts, batch.max_horizon)
    assert p_goal.expected_goal > p_base.expected_goal
    assert p_fail.pruned_branches > 0 and p_fail.actions[0].target_slot != p_base.actions[0].target_slot

    # Reversed-action invariance on _rollout_general (including tied actions).
    p_fwd = TropicalGovernorPlanner().plan(ag.hypotheses, s_base, acts, batch.max_horizon)
    p_rev = TropicalGovernorPlanner().plan(ag.hypotheses, s_base, tuple(reversed(acts)), batch.max_horizon)
    assert p_fwd.actions == p_rev.actions


def test_hopfield_context_isolation_and_sprt_early_stop() -> None:
    """Verify Hopfield context separation, _kappa surgical re-induction & SPRT early_accepted."""
    mem = ModernHopfieldMemory()
    s0, s1, act = build_world_state([0.0, 0.0], 0, 0), build_world_state([0.0, 0.0], 1, 0), Action("step", 0, 1.0)
    mem.store((
        Transition(s0, act, build_world_state([1.0, 0.0], 0, 1), 1.0, False),
        Transition(s1, act, build_world_state([-1.0, 0.0], 1, 1), -1.0, False),
    ))
    r0, r1 = mem.retrieve(s0, act), mem.retrieve(s1, act)
    assert r0 is not None and r1 is not None and float(r0[0][0].item()) > float(r1[0][0].item())

    w_lock = WORLDS.create("hybrid_lockbox")
    ag_l = CausalSheafAgent()
    used = ag_l.fit(w_lock.generate_episode(9001, 1, 8), lambda s, a: w_lock.step(s, a))
    assert used == 1 and ag_l.early_stopped_probes and ag_l._inducer.memory.retrievals >= 8


def test_efe_precision_and_real_custom_plugin_registry_swap() -> None:
    """Verify EFE precision effect, custom plugin execution, and Duplicate/Unknown guards."""
    prober = CausalEfeProber(beta_0=1.0)
    g_lo = prober.score_efe(pragmatic_risk=0.2, net_mi=1.0)
    prober.precision = 2.0
    assert prober.score_efe(pragmatic_risk=0.2, net_mi=1.0) > g_lo

    called = {"custom_plan": 0}

    class _CustomTestPlanner:
        def __init__(self, use_fail_barrier: bool = True) -> None:
            self._flag = use_fail_barrier

        def plan(
            self, hyps: tuple[HypothesisSpec, ...], state: WorldState,
            actions: tuple[Action, ...], max_horizon: int,
        ) -> PlanResult:
            called["custom_plan"] += 1
            return PlanResult((actions[-1],), 0.0, 0.0, 1, False, 0)

    PLANNERS.register("_custom_test_planner")(_CustomTestPlanner)
    try:
        with pytest.raises(KeyError, match="Duplicate"):
            PLANNERS.register("_custom_test_planner")(_CustomTestPlanner)
        with pytest.raises(KeyError, match="Unknown"):
            WORLDS.get("_nonexistent_world")
        world = WORLDS.create("hybrid_lockbox")
        batch = world.generate_episode(master_seed=1, episode_id=0, support_shots=5)
        ag = CausalSheafAgent(planner_name="_custom_test_planner")
        ag.fit(batch, lambda s, a: world.step(s, a))
        chosen = ag.act(batch.eval_start, world.available_actions(batch.eval_start))
        assert called["custom_plan"] == 1 and chosen == world.available_actions(batch.eval_start)[-1]
        assert len(INDUCERS) >= 1 and len(PRUNERS) >= 1 and len(GOVERNORS) >= 1
    finally:
        PLANNERS._items.pop("_custom_test_planner", None)
