"""Failure-Aware Tropical Bellman + Per-Action Adaptive Knee-Point & Live Tropical Channels."""

from __future__ import annotations

import math

import numpy as np
import torch

from causal_wm.contracts import Action, HypothesisSpec, PlanResult, WorldState
from causal_wm.knee_governor import action_knee_horizon, build_slot_potentials, rollout_general
from causal_wm.mechanism_sim import posterior_weights, predict_transition
from causal_wm.registry import PLANNERS
from causal_wm.worlds.base import build_world_state


@PLANNERS.register("tropical_governor")
class TropicalGovernorPlanner:
    """Worst-case Tropical Bellman planner consuming state.bivector & tropical_potential[0..1]."""

    def __init__(self, use_fail_barrier: bool = True) -> None:
        self._use_fail_barrier = use_fail_barrier
        self._cow_anchors: set[tuple[tuple[float, ...], int, int, float]] = set()
        self.knee_calls: int = 0
        self.slot_potentials: torch.Tensor | None = None

    def reset(self) -> None:
        """Clear per-episode/regime CoW fail-barrier anchors and cached slot potentials."""
        self._cow_anchors.clear()
        self.knee_calls = 0
        self.slot_potentials = None

    def _anchor_key(self, state: WorldState, act: Action) -> tuple[tuple[float, ...], int, int, float]:
        return (tuple(round(v, 6) for v in state.features), state.context, act.target_slot, round(act.value, 6))

    def _slot_tropical_priors(self, state: WorldState, slot: int) -> tuple[float, float]:
        """Read BOTH ObjectSlotState.tropical_potential[0] (phi_goal) & [1] (phi_fail)."""
        if not state.slots or slot >= len(state.slots):
            return 0.0, (1.0 if state.trap_triggered else 0.0)
        trop = state.slots[slot].tropical_potential
        return float(trop[0].item()), float(trop[1].item())

    def _rollout_route(
        self, hyp: HypothesisSpec, state: WorldState, first_act: Action, horizon: int
    ) -> tuple[float, float, bool]:
        """Multi-step route rollout with 15/30 Equator Escrow (used by BOTH full & ablated)."""
        pos_slot, cur, tot_rew, escrow_rew = hyp.parents[1], state, 0.0, 0.0
        equator = max(horizon // 2, 4)
        goal_rew_floor = min(hyp.params[7], hyp.params[11]) - 1e-6
        for step_idx in range(horizon):
            act = first_act if step_idx == 0 else Action("step", pos_slot, 1.0)
            nxt_f, rew, trap = predict_transition(hyp, cur, act)
            if trap:
                if self._use_fail_barrier and step_idx + 1 <= equator:
                    return 0.0, 1.0, True
                return tot_rew + escrow_rew + rew, 1.0, False
            if step_idx + 1 <= equator:
                escrow_rew += rew
            else:
                tot_rew += rew
            cur = build_world_state(nxt_f, cur.context, cur.step + 1, include_slots=False)
            if goal_rew_floor > 0.0 and rew >= goal_rew_floor:
                return tot_rew + escrow_rew, 0.0, False
        return tot_rew + escrow_rew, 0.0, False

    def _evaluate_action(
        self, hyps: tuple[HypothesisSpec, ...], weights: np.ndarray, state: WorldState,
        act: Action, actions: tuple[Action, ...], horizon: int,
    ) -> tuple[float, float, bool]:
        res = [
            self._rollout_route(h, state, act, horizon)
            if h.rule_kind == "trap_threshold"
            else rollout_general(h, state, act, actions, horizon)
            for h in hyps
        ]
        goals = np.array([r[0] for r in res], dtype=np.float64)
        prior_goal, prior_fail = self._slot_tropical_priors(state, act.target_slot)
        goal_warm = 0.01 * math.tanh(prior_goal)
        if self._use_fail_barrier:
            max_f = max(prior_fail, max(r[1] for r in res))
            return float(np.min(goals)) + goal_warm, max_f, any(r[2] for r in res)
        return float(np.dot(weights, goals)) + goal_warm, prior_fail, False

    def plan(
        self, hyps: tuple[HypothesisSpec, ...], state: WorldState,
        actions: tuple[Action, ...], max_horizon: int,
    ) -> PlanResult:
        """Select optimal action via Tropical Bellman + Per-Action Knee-Point + state.bivector."""
        if not actions:
            raise ValueError("Cannot plan with an empty action set")
        n_slots = len(state.features)
        if not hyps:
            self.slot_potentials = torch.zeros((n_slots, 2), dtype=torch.float32)
            p_fail = self._slot_tropical_priors(state, actions[0].target_slot)[1]
            return PlanResult((actions[0],), 0.0, p_fail, 1, False, 0)
        weights = posterior_weights(hyps)
        pairs = [(h, w) for h, w in zip(hyps, weights, strict=True) if w >= 1e-3]
        if not pairs:
            pairs = [(hyps[int(np.argmax(weights))], 1.0)]
        active_h = tuple(p[0] for p in pairs)
        active_w = np.array([p[1] for p in pairs], dtype=np.float64)
        active_w /= float(np.sum(active_w))
        remaining = max(1, max_horizon - state.step)
        evals: list[tuple[Action, float, float, bool, int]] = []
        fallback: list[tuple[Action, float, float, bool, int]] = []
        pruned = 0
        for act in actions:
            key = self._anchor_key(state, act)
            if self._use_fail_barrier and key in self._cow_anchors:
                fallback.append((act, -1e9, 1.0, False, 1))
                pruned += 1
                continue
            h_act = action_knee_horizon(active_h, state, act, remaining)
            self.knee_calls += 1
            eval_h = h_act if self._use_fail_barrier else remaining
            g, f, esc = self._evaluate_action(active_h, active_w, state, act, actions, eval_h)
            fallback.append((act, g, f, esc, h_act))
            if self._use_fail_barrier and f >= 0.5:
                self._cow_anchors.add(key)
                pruned += 1
                continue
            evals.append((act, g, f, esc, h_act))
        self.slot_potentials = build_slot_potentials(n_slots, fallback)
        pool = evals or fallback
        w_f = (1.0 + max(abs(x[1]) for x in pool) + float(remaining)) if self._use_fail_barrier else 0.0
        biv = state.bivector

        def _rank(item: tuple[Action, float, float, bool, int]) -> tuple[float, int, int, float]:
            has_flux = biv is not None and float(biv[item[0].target_slot].abs().sum().item()) > 1e-6
            return (round(item[1] - w_f * item[2], 9), int(has_flux), -item[0].target_slot, -item[0].value)

        best = max(pool, key=_rank)
        return PlanResult((best[0],), best[1], best[2], best[4], best[3], pruned)
