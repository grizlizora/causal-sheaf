"""Causal adjacency, bivectors & hypothesis posterior helpers wired to multivector.py (L3)."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch

from causal_wm.contracts import HypothesisSpec
from causal_wm.multivector import do_surgery, make_causal_bivector


@lru_cache(maxsize=512)
def _cached_adj(
    rule_kind: str, parents: tuple[int, ...], target_slot: int, params: tuple[float, ...], n_slots: int
) -> torch.Tensor:
    adj = torch.zeros((n_slots, n_slots), dtype=torch.float32)
    if rule_kind == "markov_dag":
        r1, r2, d1, d2 = params[0], params[1], int(params[2]), int(params[3])
        for comp, dag, r_w in ((parents[0:3], d1, r1), (parents[3:6], d2, r2)):
            a, b, c = comp
            if dag == 0:
                adj[a, b], adj[b, c] = r_w, r_w
            elif dag == 1:
                adj[b, a], adj[b, c] = r_w, r_w
            else:
                adj[c, b], adj[b, a] = r_w, r_w
            for node in comp:
                adj[node, target_slot] = 1.0
    elif rule_kind == "linear_causal":
        adj[parents[0], target_slot] = float(params[0])
    elif rule_kind in ("single_threshold", "conjunctive_gate", "trap_threshold"):
        for p in parents:
            adj[p, target_slot] = 1.0
    elif rule_kind == "delta_actuator":
        for p in parents:
            adj[p, target_slot] = float(params[n_slots + p])
    return adj


def hypothesis_adjacency(hyp: HypothesisSpec, n_slots: int) -> torch.Tensor:
    """Build directed causal weight matrix adj[parent, child] for `hyp`."""
    return _cached_adj(hyp.rule_kind, hyp.parents, hyp.target_slot, hyp.params, n_slots)


def hypothesis_bivector(hyp: HypothesisSpec, n_slots: int) -> torch.Tensor:
    """Skew-symmetric causal bivector B = W - W^T via multivector.make_causal_bivector."""
    return make_causal_bivector(hypothesis_adjacency(hyp, n_slots))


@lru_cache(maxsize=16)
def ones_sigma(n_slots: int) -> torch.Tensor:
    """Cached FP32 unit prior variance vector for do_surgery calls."""
    return torch.ones(n_slots, dtype=torch.float32)


def do_surgery_probe_mask(
    hyps: tuple[HypothesisSpec, ...], n_slots: int, target_slot: int, state_biv: torch.Tensor | None = None
) -> tuple[float, np.ndarray]:
    """Compute outgoing bivector flux (directly from state_biv when present) & do_surgery sig mask."""
    base_sig = ones_sigma(n_slots)
    if state_biv is not None and float(state_biv.abs().sum().item()) > 1e-6:
        biv_do, _, sig_out = do_surgery(state_biv, base_sig, target_slot)
        flux = float(biv_do[target_slot].abs().sum().item())
        return flux, sig_out.numpy().astype(np.float64)
    max_flux = 0.0
    sig_out = base_sig
    for h in hyps:
        _adj, biv, sig_out = do_surgery(hypothesis_adjacency(h, n_slots), base_sig, target_slot)
        flux = float(biv[target_slot].abs().sum().item())
        if flux > max_flux:
            max_flux = flux
    return max_flux, sig_out.numpy().astype(np.float64)


def context_gate_for(hyp: HypothesisSpec, slot: int, ctx: int) -> float:
    """Return inhibitory T-reg gate g_e(c) in [0, 1] for (slot, ctx); default 1.0."""
    for (s_id, c_id), gate in hyp.context_gates:
        if s_id == slot and c_id == ctx:
            return gate
    return 1.0


def context_mod_for(hyp: HypothesisSpec, slot: int, ctx: int) -> float | None:
    """Return surgically re-induced contextual weight for (slot, ctx), or None."""
    for (s_id, c_id), val in hyp.context_mods:
        if s_id == slot and c_id == ctx:
            return val
    return None


def posterior_weights(hyps: tuple[HypothesisSpec, ...]) -> np.ndarray:
    """Exact log-sum-exp normalized posterior weights from MDL scores in nats."""
    scores = np.array([h.log_posterior for h in hyps], dtype=np.float64)
    probs = np.exp(np.clip(scores - float(np.max(scores)), -60.0, 0.0))
    return probs / float(np.sum(probs))


def update_markov_edge_gain(
    hyp: HypothesisSpec, act_s: int, act_v: float, f0: tuple[float, ...], f1: tuple[float, ...]
) -> HypothesisSpec:
    """Estimate overwritten downstream edge gain abs(f1[s]) / abs(act_v) from do() probe."""
    cand = hyp
    for idx, comp in enumerate((hyp.parents[0:3], hyp.parents[3:6])):
        if act_s in comp:
            ratios = [
                abs(f1[s]) / abs(act_v)
                for s in comp
                if s != act_s and abs(f1[s]) > 0.2 and abs(f1[s] - f0[s]) > 1e-6
            ]
            if ratios:
                p_list = list(cand.params)
                p_list[idx] = 0.2 * p_list[idx] + 0.8 * max(ratios)
                cand = replace(cand, params=tuple(p_list))
    return cand


def compute_epistemic_tensor(
    hyps: tuple[HypothesisSpec, ...], n_slots: int, kappa: dict[int, float] | float = 0.0
) -> torch.Tensor:
    """Build [N, 3] epistemic tensor (slot_var, hyp_entropy, kappa_i); 0.0 uncertainty when |hyps| == 1."""
    ep = torch.zeros((n_slots, 3), dtype=torch.float32)
    if not hyps:
        return ep
    w = posterior_weights(hyps)
    ep[:, 0] = 0.0 if len(hyps) <= 1 else float(1.0 - np.max(w))
    ep[:, 1] = float(-np.sum(w * np.log(np.clip(w, 1e-12, 1.0))))
    if isinstance(kappa, dict):
        for i in range(n_slots):
            ep[i, 2] = float(kappa.get(i, 0.0))
    else:
        ep[:, 2] = float(kappa)
    return ep
