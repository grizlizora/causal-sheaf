"""Version-space conjunctive induction, probe unpinning, ESS tempering & sheaf quorum fusion."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from causal_wm.contracts import HypothesisSpec, Transition


def conjunctive_version_space(
    pos: Sequence[tuple[float, ...]], neg: Sequence[tuple[float, ...]], i: int, j: int
) -> list[tuple[float, float, tuple[tuple[str, float], ...]]]:
    """Compute partner-active feasible threshold box and separating midpoint/lower-quarter pairs."""
    p_i, p_j = min(f[i] for f in pos), min(f[j] for f in pos)
    n_i_act = [f[i] for f in neg if f[i] < p_i and f[j] >= 0.5 * p_j]
    if not n_i_act:
        n_i_act = [f[i] for f in neg if f[i] < p_i]
    n_j_act = [f[j] for f in neg if f[j] < p_j and f[i] >= 0.5 * p_i]
    if not n_j_act:
        n_j_act = [f[j] for f in neg if f[j] < p_j]
    lo_i = max(n_i_act) if n_i_act else (0.0 if p_i > 0.0 else p_i - 1.0)
    lo_j = max(n_j_act) if n_j_act else (0.0 if p_j > 0.0 else p_j - 1.0)
    hi_i, hi_j = p_i, p_j
    meta = (("free_params", 2.0), ("lo_i", lo_i), ("hi_i", hi_i), ("lo_j", lo_j), ("hi_j", hi_j))

    def _valid(ti: float, tj: float) -> bool:
        return all(f[i] > ti and f[j] > tj for f in pos) and all(not (f[i] > ti and f[j] > tj) for f in neg)

    out: list[tuple[float, float, tuple[tuple[str, float], ...]]] = []
    mi, mj = 0.5 * (lo_i + hi_i), 0.5 * (lo_j + hi_j)
    if _valid(mi, mj):
        out.append((mi, mj, meta))
    qi, qj = lo_i + 0.25 * (hi_i - lo_i), lo_j + 0.25 * (hi_j - lo_j)
    if max(abs(qi - mi), abs(qj - mj)) > 1e-4 and _valid(qi, qj):
        out.append((qi, qj, meta))
    return out


def refine_conjunctive_with_probe(h: HypothesisSpec, probe_tr: Transition) -> HypothesisSpec:
    """Update conjunctive_gate version-space bounds and thresholds from an observed do() probe."""
    if h.rule_kind != "conjunctive_gate" or len(h.parents) < 2 or len(h.params) < 2:
        return h
    i, j = h.parents[0], h.parents[1]
    ti, tj = h.params[0], h.params[1]
    meta = dict(h.metadata)
    lo_i = meta.get("lo_i", 0.0)
    hi_i = meta.get("hi_i", max(ti, 0.0) * 2.0)
    lo_j = meta.get("lo_j", 0.0)
    hi_j = meta.get("hi_j", max(tj, 0.0) * 2.0)
    feat = list(probe_tr.state.features)
    act_s = probe_tr.action.target_slot
    if probe_tr.action.kind == "do" and act_s != h.target_slot:
        feat[act_s] = float(probe_tr.action.value)
    f_i, f_j = feat[i], feat[j]
    y = probe_tr.next_state.features[h.target_slot]
    if y >= 0.5:
        hi_i, hi_j = min(hi_i, f_i), min(hi_j, f_j)
        if ti >= f_i:
            ti = min(ti, 0.5 * (lo_i + f_i)) if lo_i < f_i else (f_i - 1e-3)
        if tj >= f_j:
            tj = min(tj, 0.5 * (lo_j + f_j)) if lo_j < f_j else (f_j - 1e-3)
    elif f_i > ti and f_j > tj:
        if act_s == i:
            lo_i = max(lo_i, f_i)
            ti = 0.5 * (lo_i + hi_i) if lo_i < hi_i else (lo_i + 1e-3)
        elif act_s == j:
            lo_j = max(lo_j, f_j)
            tj = 0.5 * (lo_j + hi_j) if lo_j < hi_j else (lo_j + 1e-3)
    meta["lo_i"], meta["hi_i"], meta["lo_j"], meta["hi_j"] = lo_i, hi_i, lo_j, hi_j
    return replace(h, params=(ti, tj), metadata=tuple(meta.items()))


def solve_ess_beta(log_weights: np.ndarray, min_ess_frac: float = 0.0) -> np.ndarray:
    """32-step monotonic bisection tempering beta in [0, 1] so ESS >= max(sqrt(M), min_ess_frac*M)."""
    lw = np.asarray(log_weights, dtype=np.float64)
    m = int(lw.size)
    if m == 0:
        return lw
    if m == 1:
        return np.ones(1, dtype=np.float64)
    shifted = lw - float(np.max(lw))

    def _weights(beta: float) -> np.ndarray:
        w = np.exp(np.clip(beta * shifted, -60.0, 0.0))
        return np.asarray(w / float(np.sum(w)), dtype=np.float64)

    target = min(float(m), max(math.sqrt(float(m)), float(min_ess_frac) * float(m)))
    w1 = _weights(1.0)
    if (1.0 / float(np.sum(w1 * w1))) >= target:
        return w1
    lo, hi = 0.0, 1.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        wm = _weights(mid)
        if (1.0 / float(np.sum(wm * wm))) >= target:
            lo = mid
        else:
            hi = mid
    return _weights(lo)


def sheaf_quorum_fuse(
    preds: np.ndarray, weights: np.ndarray, scale: float = 1e-3
) -> tuple[float, float, bool]:
    """O(m) complete-graph Dirichlet energy, MAD quarantine & 50/50 bimodal split quorum guard."""
    x = np.asarray(preds, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    m = int(x.size)
    if m == 0:
        return 0.0, 0.0, True
    if m == 1:
        return float(x[0]), 0.0, True
    s1, s2 = float(np.sum(x)), float(np.sum(x * x))
    e_dir = max(0.0, (float(m) * s2 - s1 * s1) / float(max(m - 1, 1)))
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    mask = np.abs(x - med) / max(1.4826 * mad, scale) <= 3.5
    valid = x[mask]
    spread_ok = (
        int(valid.size) >= max(2, (m + 1) // 2)
        and float(np.max(valid) - np.min(valid)) <= max(6.0 * scale, 0.35 * max(abs(med), 1e-6))
    )
    w_sum = float(np.sum(w))
    w_norm = (w / w_sum) if w_sum > 1e-12 else np.full(m, 1.0 / float(m), dtype=np.float64)
    w_valid_mass = float(np.sum(w_norm[mask]))
    if spread_ok and w_valid_mass >= 0.5:
        wv = w_norm[mask] / w_valid_mass
        return float(np.dot(wv, valid)), e_dir, True
    return float(np.dot(w_norm, x)), e_dir, bool(spread_ok)
