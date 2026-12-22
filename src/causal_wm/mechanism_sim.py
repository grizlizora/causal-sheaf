"""Pure deterministic hypothesis simulator wired to 2D PGA bivector & Pearl do_surgery."""

from __future__ import annotations

import math

import numpy as np
import torch

from causal_wm.causal_graph import (
    context_gate_for,
    context_mod_for,
    hypothesis_adjacency,
    ones_sigma,
    posterior_weights,
)
from causal_wm.contracts import Action, HypothesisSpec, WorldState
from causal_wm.multivector import do_surgery

__all__ = [
    "context_gate_for",
    "context_mod_for",
    "hypothesis_adjacency",
    "posterior_weights",
    "predict_transition",
]


def _meta(hyp: HypothesisSpec, key: str, default: float = 0.0) -> float:
    for k, v in hyp.metadata:
        if k == key:
            return v
    return default


def _pred_markov(
    hyp: HypothesisSpec, feat: list[float], action: Action, adj: torch.Tensor
) -> tuple[list[float], float]:
    c1, c2 = hyp.parents[0:3], hyp.parents[3:6]
    w1, w2 = hyp.params[4], hyp.params[5]
    if action.kind == "do" and action.target_slot != hyp.target_slot:
        s0 = action.target_slot
        feat[s0] = float(action.value)
        adj_rows = adj.tolist()
        active = {s0}
        for _ in range(2):
            nxt_active: set[int] = set()
            for u in active:
                row_u = adj_rows[u]
                fu = feat[u]
                for v in hyp.parents:
                    w_uv = row_u[v]
                    if w_uv > 1e-6 or w_uv < -1e-6:
                        feat[v] = w_uv * fu
                        nxt_active.add(v)
            active = nxt_active
    m1 = float(np.clip(min(feat[s] for s in c1), 0.0, 1.0))
    m2 = float(np.clip(min(feat[s] for s in c2), 0.0, 1.0))
    y = w1 * m1 + w2 * m2
    feat[hyp.target_slot] = y
    return feat, y


def _pred_trap(hyp: HypothesisSpec, feat: list[float], action: Action) -> tuple[list[float], float, bool]:
    r_slot, p_slot, l_slot = hyp.parents[0], hyp.parents[1], hyp.parents[2]
    (
        r_trap, p_trap, tau_lo, tau_hi, is_band, offload_val,
        r_short_s, r_short_g, h_short, r_det_e, r_det_s, r_det_g, h_det, r_fail,
    ) = hyp.params[:14]
    pos, route, load, integ = feat[p_slot], feat[r_slot], feat[l_slot], feat[hyp.target_slot]
    if action.kind == "do" and action.target_slot == l_slot:
        load, pos = float(action.value), pos + 1.0
    elif route == 0.0 and action.target_slot == r_slot:
        route, pos = float(action.value), 1.0
        if abs(route - r_trap) > 0.5:
            load = offload_val
    else:
        pos += 1.0
    over = (tau_lo < load < tau_hi) if is_band > 0.5 else (load > tau_lo)
    trap = abs(route - r_trap) < 0.5 and abs(pos - p_trap) < 0.5 and over
    if trap:
        integ = 0.0
    feat[p_slot], feat[r_slot], feat[l_slot], feat[hyp.target_slot] = pos, route, load, integ
    if trap:
        return feat, r_fail, True
    if abs(route - r_trap) < 0.5:
        return feat, (r_short_g if pos >= h_short else r_short_s), False
    return feat, (r_det_g if pos >= h_det else (r_det_e if pos == 1.0 else r_det_s)), False


def predict_transition(
    hyp: HypothesisSpec, state: WorldState, action: Action
) -> tuple[tuple[float, ...], float, bool]:
    """Predict (next_features, reward, trap_risk) using explicit Pearl do_surgery on do()."""
    feat, n = list(state.features), len(state.features)
    adj: torch.Tensor | None = None
    biv: torch.Tensor | None = None
    if action.kind == "do":
        adj, biv, _sig = do_surgery(hypothesis_adjacency(hyp, n), ones_sigma(n), action.target_slot)
    kind = hyp.rule_kind
    if kind in ("single_threshold", "conjunctive_gate"):
        if action.target_slot != hyp.target_slot:
            feat[action.target_slot] = float(action.value)
        ok = all(
            (biv is None or float(biv[p, hyp.target_slot].item()) > 0.0) and feat[p] > t
            for p, t in zip(hyp.parents, hyp.params, strict=True)
        )
        feat[hyp.target_slot] = 1.0 if ok else 0.0
        return tuple(feat), feat[hyp.target_slot], False
    if kind == "linear_causal":
        if action.target_slot != hyp.target_slot:
            feat[action.target_slot] = float(action.value)
        slope = float(biv[hyp.parents[0], hyp.target_slot].item()) if biv is not None else hyp.params[1]
        y = slope * feat[hyp.parents[0]]
        feat[hyp.target_slot] = y
        return tuple(feat), y, False
    if kind == "delta_actuator":
        s = action.target_slot
        gate, mod = context_gate_for(hyp, s, state.context), context_mod_for(hyp, s, state.context)
        eff_w = (gate * hyp.params[s]) if mod is None else (gate * hyp.params[s] + (1.0 - gate) * mod)
        prev_val, cap = feat[s], _meta(hyp, f"cap_{s}", math.inf)
        feat[s] = prev_val + eff_w * float(action.value)
        dy = hyp.params[n + s] * (min(feat[s], cap) - min(prev_val, cap))
        feat[hyp.target_slot] += dy
        return tuple(feat), dy, False
    if kind == "markov_dag":
        f_out, rew = _pred_markov(hyp, feat, action, adj if adj is not None else hypothesis_adjacency(hyp, n))
        return tuple(f_out), rew, False
    if kind == "trap_threshold":
        f_out, rew, trap = _pred_trap(hyp, feat, action)
        return tuple(f_out), rew, trap
    raise ValueError(f"Unsupported hypothesis rule_kind: {kind!r}")
