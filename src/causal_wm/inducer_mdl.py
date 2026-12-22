"""5-10 Shot Unified MDL Pool, Modern Hopfield 1-Shot & Surgical Node Re-Induction."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

import causal_wm.inducer_structural as inds
from causal_wm.causal_graph import update_markov_edge_gain
from causal_wm.contracts import Action, EpisodeBatch, HypothesisSpec, Intervention, Transition, WorldState
from causal_wm.hopfield_memory import ModernHopfieldMemory
from causal_wm.inducer_graphical import propose_linear_confounded, propose_markov_dag_candidates
from causal_wm.mechanism_sim import posterior_weights, predict_transition
from causal_wm.registry import INDUCERS
from causal_wm.version_space import refine_conjunctive_with_probe, sheaf_quorum_fuse

_SIGMA_FLOOR = 1e-2  # Empirical MLE noise variance floor for unified-pool MDL in nats.


@INDUCERS.register("mdl_superposition")
class MdlSuperpositionInducer:
    """Unified Bayesian MDL (nats) superposition + Hopfield prior + surgical re-induction."""

    def __init__(self, max_hyps: int = 32) -> None:
        self._max_hyps, self.memory = max_hyps, ModernHopfieldMemory()
        self._probe_xy: dict[int, list[tuple[float, float]]] = {}
        self.surgical_reinductions: int = 0

    def _score_mdl(self, hyps: list[HypothesisSpec], data: tuple[Transition, ...]) -> tuple[HypothesisSpec, ...]:
        if not hyps: return ()  # noqa: E701
        k, sses, hop_priors = max(len(data), 1), [], []
        mem_cache = [self.memory.retrieve(tr.state, tr.action) for tr in data]
        for h in hyps:
            sse, h_sse = 0.0, 0.0
            for tr, m_rec in zip(data, mem_cache, strict=True):
                pf, pr, pt = predict_transition(h, tr.state, tr.action)
                pf_arr = np.array(pf, dtype=np.float64)
                sse += float(np.sum((pf_arr - np.array(tr.next_state.features)) ** 2))
                if m_rec is not None:
                    h_sse += m_rec[1] * float(np.sum((pf_arr - m_rec[0].numpy().astype(np.float64)) ** 2))
                if h.rule_kind in ("delta_actuator", "trap_threshold"):
                    sse += (pr - tr.reward) ** 2 + 4.0 * (float(pt) - float(tr.next_state.trap_triggered)) ** 2
                elif tr.next_state.trap_triggered:
                    sse += 4.0
            sses.append(sse)
            hop_priors.append(min(0.25, 0.05 * h_sse / k))
        sig2 = max(min(sses) / k, _SIGMA_FLOOR)
        const = -0.5 * k * math.log(2.0 * math.pi * sig2)
        scored = []
        for h, sse, h_pen in zip(hyps, sses, hop_priors, strict=True):
            meta = dict(h.metadata)
            s_ll = 0.05 * meta.get("struct_ll", 0.0) if h.rule_kind == "markov_dag" else 0.0
            pen = h.code_length_nats + 0.5 * meta.get("free_params", float(len(h.params))) * math.log(k + 1.0)
            scored.append(replace(h, log_posterior=(-0.5 * sse / sig2 + const + s_ll) - pen - h_pen))
        return tuple(sorted(scored, key=lambda item: item.log_posterior, reverse=True)[: self._max_hyps])

    def induce(self, batch: EpisodeBatch) -> tuple[HypothesisSpec, ...]:
        """Populate unified candidate pool from ALL applicable builders and score jointly by MDL."""
        self.memory, self._probe_xy = ModernHopfieldMemory(), {}
        self.memory.store(batch.support)
        builders = (
            inds.propose_trap_candidates, inds.propose_delta_candidates,
            propose_markov_dag_candidates, inds.propose_conjunctive_candidates, propose_linear_confounded,
        )
        return self._score_mdl([h for fn in builders for h in fn(batch)], batch.support)

    def refine_with_probe(
        self, hyps: tuple[HypothesisSpec, ...], probe_tr: Transition
    ) -> tuple[HypothesisSpec, ...]:
        """Bayesian precision-weighted slope update & MDL log-likelihood update from do() probe."""
        self.memory.store((probe_tr,))
        if not hyps: return hyps  # noqa: E701
        st, ns, act = probe_tr.state, probe_tr.next_state, probe_tr.action
        obs, act_s, act_v = np.array(ns.features, dtype=np.float64), act.target_slot, act.value
        if abs(act_v) > 1e-6:
            for ts in {h.target_slot for h in hyps if h.rule_kind == "linear_causal" and act_s == h.parents[0]}:
                self._probe_xy.setdefault(act_s, []).append((act_v, ns.features[ts]))
        updated: list[HypothesisSpec] = []
        for h in hyps:
            cand = h
            if h.rule_kind == "linear_causal" and act_s == h.parents[0] and abs(act_v) > 1e-6:
                pts = self._probe_xy.get(act_s, [])
                num = 1e-3 * h.params[0] + 50.0 * sum(x * y for x, y in pts)
                den = 1e-3 + 50.0 * sum(x * x for x, _ in pts)
                cand = replace(h, params=(num / den, h.params[1]))
            elif h.rule_kind == "markov_dag" and abs(act_v) > 1e-6:
                cand = update_markov_edge_gain(h, act_s, act_v, st.features, ns.features)
            elif h.rule_kind == "conjunctive_gate":
                cand = refine_conjunctive_with_probe(cand, probe_tr)
            pf = np.array(predict_transition(cand, st, probe_tr.action)[0], dtype=np.float64)
            sse = float(np.sum((pf - obs) ** 2))
            updated.append(replace(cand, log_posterior=cand.log_posterior - 0.5 * sse / 0.02))
        return tuple(sorted(updated, key=lambda item: item.log_posterior, reverse=True)[: self._max_hyps])

    def surgical_reinduce_node(
        self, hyps: tuple[HypothesisSpec, ...], slot: int, ctx: int, tr: Transition
    ) -> tuple[HypothesisSpec, ...]:
        """Surgically re-induce mechanism ONLY for `(slot, ctx)`, keeping all other slots intact."""
        self.memory.store((tr,))
        if abs(tr.action.value) < 1e-6:
            return hyps
        self.surgical_reinductions += 1
        w_new = (tr.next_state.features[slot] - tr.state.features[slot]) / tr.action.value
        out: list[HypothesisSpec] = []
        for h in hyps:
            if h.rule_kind != "delta_actuator":
                out.append(h); continue  # noqa: E702
            gates, mods = dict(h.context_gates), dict(h.context_mods)
            gates[(slot, ctx)], mods[(slot, ctx)] = 0.0, w_new
            gates.setdefault((slot, 0), 1.0)
            g_t, m_t = tuple(sorted(gates.items())), tuple(sorted(mods.items()))
            out.append(replace(h, context_gates=g_t, context_mods=m_t))
        return tuple(out)

    def predict_counterfactual(
        self, hyps: tuple[HypothesisSpec, ...], state: WorldState,
        intervention: Intervention, target_slot: int | None = None,
    ) -> float:
        """Posterior-weighted Pearl do(X) expectation blended with ModernHopfield episodic prior."""
        act = Action("do", intervention.target_slot, intervention.value)
        mem = self.memory.retrieve(state, act)
        t_slot = hyps[0].target_slot if hyps else (target_slot if target_slot is not None else 0)
        if not hyps:
            return float(mem[0][t_slot].item()) if mem is not None else 0.0
        preds = np.array([predict_transition(h, state, act)[0][t_slot] for h in hyps], dtype=np.float64)
        w = posterior_weights(hyps)
        act_m = w >= 1e-3
        p_use, w_use = (preds[act_m], w[act_m]) if bool(act_m.any()) else (preds, w)
        post_val, _, q_ok = sheaf_quorum_fuse(p_use, w_use)
        if mem is not None and len(p_use) > 1 and (not q_ok or float(np.var(p_use)) > 0.5):
            a = (0.15 if not q_ok else 0.05) * mem[1]
            return (1.0 - a) * post_val + a * float(mem[0][t_slot].item())
        return post_val
