"""Graphical candidate mechanism generators: Markov-equivalent DAGs & confounded slopes."""

from __future__ import annotations

import itertools
import math

import numpy as np

from causal_wm.contracts import EpisodeBatch, HypothesisSpec


def _gauss_hub_ll(x: np.ndarray, a: int, b: int, c: int) -> float:
    """Exact Gaussian log-likelihood in nats for Markov-equivalent chain/fork with hub `b`."""
    xb = x[:, b]
    vb = float(np.var(xb)) + 1e-6
    ll = -0.5 * x.shape[0] * math.log(2.0 * math.pi * vb)
    for leaf in (a, c):
        xl = x[:, leaf]
        slope = float(np.cov(xb, xl, ddof=0)[0, 1]) / vb
        resid_var = float(np.var(xl - slope * xb)) + 1e-6
        ll -= 0.5 * x.shape[0] * math.log(2.0 * math.pi * resid_var)
    return float(ll)


def _ols_edge_gain(x: np.ndarray, comp: tuple[int, int, int]) -> float:
    """Estimate undirected edge gain directly from OLS slopes (zero hardcoded clamp)."""
    a, b, c = comp
    vb = float(np.var(x[:, b])) + 1e-6
    s1 = abs(float(np.cov(x[:, b], x[:, a], ddof=0)[0, 1]) / vb)
    s2 = abs(float(np.cov(x[:, b], x[:, c], ddof=0)[0, 1]) / vb)
    return 0.5 * (s1 + s2)


def _fit_target_weights(
    x: np.ndarray, y: np.ndarray, c1: tuple[int, int, int], c2: tuple[int, int, int]
) -> tuple[float, float]:
    """Induce readout weights (w1, w2) for y ~ w1*clip(min(c1),0,1) + w2*clip(min(c2),0,1)."""
    m1 = np.clip(np.min(x[:, list(c1)], axis=1), 0.0, 1.0)
    m2 = np.clip(np.min(x[:, list(c2)], axis=1), 0.0, 1.0)
    design = np.stack((m1, m2), axis=1)
    if float(np.sum(design * design)) < 1e-6:
        # Pure symmetric fallback from empirical max target scale when all K=5 draws < 0.
        scale = max(float(np.max(y)), 1.0) * 0.5
        return scale, scale
    reg = 1e-4 * np.eye(2, dtype=np.float64)
    w = np.linalg.solve(design.T @ design + reg, design.T @ y)
    # If one component never crossed > 0 in K=5 draws, share symmetric weight with observed comp.
    if float(np.sum(m1 * m1)) < 1e-6 and float(np.sum(m2 * m2)) >= 1e-6:
        return float(w[1]), float(w[1])
    if float(np.sum(m2 * m2)) < 1e-6 and float(np.sum(m1 * m1)) >= 1e-6:
        return float(w[0]), float(w[0])
    return float(w[0]), float(w[1])


def propose_markov_dag_candidates(batch: EpisodeBatch) -> list[HypothesisSpec]:
    """Cluster 6 non-target slots into top-3 Gaussian-MDL Markov-equivalent pairs (27 <= 32)."""
    non_y = [i for i in range(batch.n_slots) if i != batch.target_slot]
    if len(non_y) != 6 or any(t.state.features != t.next_state.features for t in batch.support):
        return []
    x = np.array([t.state.features for t in batch.support], dtype=np.float64)
    y = np.array([t.next_state.features[batch.target_slot] for t in batch.support], dtype=np.float64)
    ranked: list[tuple[float, tuple[int, int, int], tuple[int, int, int]]] = []
    first = non_y[0]
    for rest in itertools.combinations(non_y[1:], 2):
        g1 = (first, rest[0], rest[1])
        g2 = tuple(s for s in non_y if s not in g1)
        for o1 in ((g1[1], g1[0], g1[2]), (g1[0], g1[1], g1[2]), (g1[0], g1[2], g1[1])):
            ll1 = _gauss_hub_ll(x, o1[0], o1[1], o1[2])
            for o2 in ((g2[1], g2[0], g2[2]), (g2[0], g2[1], g2[2]), (g2[0], g2[2], g2[1])):
                ranked.append((ll1 + _gauss_hub_ll(x, o2[0], o2[1], o2[2]), o1, o2))
    ranked.sort(key=lambda item: item[0], reverse=True)
    hyps: list[HypothesisSpec] = []
    for s_idx, (ll_tot, c1, c2) in enumerate(ranked[:2]):
        r1, r2 = _ols_edge_gain(x, c1), _ols_edge_gain(x, c2)
        w1, w2 = _fit_target_weights(x, y, c1, c2)
        for d1 in range(3):
            for d2 in range(3):
                hyps.append(
                    HypothesisSpec(
                        f"dag_s{s_idx}_{d1}_{d2}", "markov_dag", c1 + c2, batch.target_slot,
                        (r1, r2, float(d1), float(d2), w1, w2), 0.0, 4.0 * math.log(batch.n_slots + 1),
                        metadata=(("struct_ll", ll_tot), ("free_params", 4.0)),
                    )
                )
    return hyps


def propose_linear_confounded(batch: EpisodeBatch) -> list[HypothesisSpec]:
    """Superposition of direct & Simpson-confounded continuous slopes (same P(Y|X), distinct do(X))."""
    x = np.array([t.state.features for t in batch.support], dtype=np.float64)
    y = np.array([t.next_state.features[batch.target_slot] for t in batch.support], dtype=np.float64)
    if all(abs(float(v)) < 1e-6 or abs(float(v) - 1.0) < 1e-6 for v in y):
        return []
    non_y = [i for i in range(batch.n_slots) if i != batch.target_slot]
    best_s = max(
        non_y,
        key=lambda i: abs(float(np.cov(x[:, i], y, ddof=0)[0, 1])) / math.sqrt(float(np.var(x[:, i])) + 1e-12),
    )
    vx = float(np.var(x[:, best_s])) + 1e-6
    w_obs = float(np.cov(x[:, best_s], y, ddof=0)[0, 1]) / vx
    slopes = (w_obs, -0.7 * w_obs, -0.4 * w_obs, 0.5 * w_obs, 0.0)
    base_code = math.log(batch.n_slots + 1)
    return [
        HypothesisSpec(
            f"lin_{best_s}_{idx}", "linear_causal", (best_s,), batch.target_slot, (float(w), w_obs),
            0.0, base_code + (0.0 if idx == 0 else 0.35), metadata=(("free_params", 1.0),),
        )
        for idx, w in enumerate(slopes)
    ]
