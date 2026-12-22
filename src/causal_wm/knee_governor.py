"""Adaptive Knee-Point Horizon Governor (zero static horizon constant)."""

from __future__ import annotations

import numpy as np
import torch

from causal_wm.contracts import Action, HypothesisSpec, WorldState
from causal_wm.mechanism_sim import predict_transition
from causal_wm.worlds.base import build_world_state


def build_slot_potentials(
    n_slots: int, all_evals: list[tuple[Action, float, float, bool, int]]
) -> torch.Tensor:
    """Aggregate per-slot (phi_goal, phi_fail) tropical potentials across evaluated actions."""
    pot = torch.zeros((n_slots, 2), dtype=torch.float32)
    by_slot: dict[int, list[tuple[float, float]]] = {}
    for act, g, f, _esc, _h in all_evals:
        by_slot.setdefault(act.target_slot, []).append((g, f))
    for s_id, pairs in by_slot.items():
        pot[s_id, 0] = float(max(g for g, _ in pairs))
        pot[s_id, 1] = float(min(f for _, f in pairs))
    return pot


def rollout_general(
    hyp: HypothesisSpec, state: WorldState, first_act: Action,
    actions: tuple[Action, ...], horizon: int,
) -> tuple[float, float, bool]:
    """Multi-step greedy Bellman rollout up to full `h_opt` with deterministic tie-break."""
    nxt_f, r1, t1 = predict_transition(hyp, state, first_act)
    if t1:
        return r1, 1.0, False
    if r1 >= 0.90:
        return r1 + 1.0, 0.0, False
    total, discount = r1, 0.9
    cur = build_world_state(nxt_f, state.context, state.step + 1, include_slots=False)
    for _ in range(max(0, horizon - 1)):
        _best_a, (nf, rk, tk) = max(
            ((a, predict_transition(hyp, cur, a)) for a in actions),
            key=lambda pair: (round(pair[1][1], 9), -pair[0].target_slot, -pair[0].value),
        )
        total += discount * rk
        if tk:
            return total, 1.0, False
        if rk >= 0.90:
            return total + discount, 0.0, False
        cur = build_world_state(nf, cur.context, cur.step + 1, include_slots=False)
        discount *= 0.9
    return total, 0.0, False


def adaptive_knee_horizon(divergence_curve: tuple[float, ...], max_horizon: int) -> int:
    """Compute H_opt from perpendicular distance to chord (0, ys[0]) -> (1, ys[-1]) + flatness guard."""
    n = len(divergence_curve)
    if n <= 2:
        return max(1, min(max_horizon, n))
    arr = np.array(divergence_curve, dtype=np.float64)
    span = float(np.max(arr) - np.min(arr))
    if span < 1e-6:
        return max(1, min(max_horizon, n))
    xs = np.linspace(0.0, 1.0, n)
    ys = (arr - float(np.min(arr))) / span
    dy = float(ys[-1] - ys[0])
    dev = np.abs(dy * xs - (ys - ys[0])) / float(np.hypot(1.0, dy))
    if float(np.max(dev)) < 1e-4:
        return max(1, min(max_horizon, n))
    h_knee = int(np.argmax(dev)) + 1
    return max(1, min(max_horizon, h_knee))


def action_knee_horizon(
    active_h: tuple[HypothesisSpec, ...], state: WorldState, act: Action, remaining: int
) -> int:
    """Compute per-action epistemic divergence curve & Adaptive Knee-Point H_opt."""
    if len(active_h) <= 1:
        return adaptive_knee_horizon((0.0,) * remaining, remaining)
    div_curve: list[float] = []
    probe_s = state
    is_trap = active_h[0].rule_kind == "trap_threshold"
    for step_i in range(remaining):
        act_k = Action("step", active_h[0].parents[1], 1.0) if step_i > 0 and is_trap else act
        preds = [np.array(predict_transition(h, probe_s, act_k)[0]) for h in active_h]
        div_curve.append(max(float(np.linalg.norm(p - preds[0])) for p in preds))
        probe_s = build_world_state(preds[0].tolist(), probe_s.context, probe_s.step + 1, include_slots=False)
    return adaptive_knee_horizon(tuple(div_curve), remaining)
