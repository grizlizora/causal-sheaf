"""Wald SPRT Immune Pruning + Scale-Free Conformal ACI + T-reg Contextual Gating."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Protocol

import numpy as np

from causal_wm.conformal_aci import ScaleFreeConformalMonitor, binary_context_mi
from causal_wm.contracts import HypothesisSpec, Transition
from causal_wm.mechanism_sim import posterior_weights, predict_transition
from causal_wm.multivector import sheaf_coboundary_residual, update_shift_alarm
from causal_wm.registry import PRUNERS

_binary_context_mi = binary_context_mi


class _SurgicalInducer(Protocol):
    def surgical_reinduce_node(
        self, hyps: tuple[HypothesisSpec, ...], slot: int, ctx: int, tr: Transition
    ) -> tuple[HypothesisSpec, ...]: ...


def _maybe_cap_delta(h: HypothesisSpec, tr: Transition, slot: int) -> HypothesisSpec:
    if h.rule_kind != "delta_actuator":
        return h
    dx = tr.next_state.features[slot] - tr.state.features[slot]
    dy = tr.next_state.features[h.target_slot] - tr.state.features[h.target_slot]
    if abs(dx) > 0.25 and abs(dy) < 1e-4 and abs(h.params[len(tr.state.features) + slot]) > 0.1:
        meta = dict(h.metadata)
        meta[f"cap_{slot}"] = min(meta.get(f"cap_{slot}", math.inf), tr.state.features[slot])
        return replace(h, metadata=tuple(sorted(meta.items())))
    return h


@PRUNERS.register("sprt_treg")
class SprtTregPruner:
    """Sequential Wald SPRT falsifier paired with Conformal ACI, MI T-reg & kappa re-induction."""

    def __init__(self, alpha: float = 0.05, beta: float = 0.05, allostatic_gamma: float = 0.7) -> None:
        self._tau_del, self._tau_keep = math.log((1.0 - beta) / alpha), math.log(beta / (1.0 - alpha))
        self._gamma = allostatic_gamma
        self._llr: dict[str, float] = {}
        self._ctx_errors: dict[int, list[tuple[int, int]]] = {}
        self._kappa: dict[int, float] = {}
        self._conformal = ScaleFreeConformalMonitor()
        self.early_accepted: set[str] = set()

    @property
    def shift_alarms(self) -> dict[int, float]:
        return dict(self._kappa)

    def seed_from_support(self, hyps: tuple[HypothesisSpec, ...], support: tuple[Transition, ...]) -> None:
        """Seed per-slot conformal baseline & (context, is_error) history; reset SPRT state."""
        self._ctx_errors, self._kappa = {}, {}
        self._llr.clear(); self.early_accepted.clear(); self._conformal.reset()  # noqa: E702
        if not hyps:
            return
        slot_errs: dict[int, list[tuple[int, float]]] = {}
        slot_scales: dict[int, float] = {}
        for tr in support:
            s = tr.action.target_slot
            err_sq = (tr.next_state.features[s] - predict_transition(hyps[0], tr.state, tr.action)[0][s]) ** 2
            slot_errs.setdefault(s, []).append((tr.state.context, err_sq))
            slot_scales[s] = max(slot_scales.get(s, 0.0), abs(tr.next_state.features[s]))
        for s, pairs in slot_errs.items():
            self._conformal.seed_slot(s, [e for _, e in pairs], slot_scales[s])
            thr = self._conformal.threshold(s)
            self._ctx_errors[s] = [(ctx, int(e > thr)) for ctx, e in pairs]

    def is_early_accepted(self, hyps: tuple[HypothesisSpec, ...]) -> bool:
        """Return True when top hypothesis is SPRT-accepted with no close competitor."""
        return bool(hyps) and hyps[0].hyp_id in self.early_accepted and (
            len(hyps) == 1 or (hyps[0].log_posterior - hyps[1].log_posterior) >= self._tau_del
        )

    def prune_with_probe(
        self, hyps: tuple[HypothesisSpec, ...], probe_tr: Transition
    ) -> tuple[HypothesisSpec, ...]:
        """Apply Wald SPRT log-Bayes factor update with deletion & early-accept bounds."""
        if len(hyps) <= 1:
            return hyps
        obs, weights = np.array(probe_tr.next_state.features, dtype=np.float64), posterior_weights(hyps)
        errs = [
            float(np.sum((np.array(predict_transition(h, probe_tr.state, probe_tr.action)[0]) - obs) ** 2))
            for h in hyps
        ]
        act_errs = sorted(e for e, w in zip(errs, weights, strict=True) if w >= 1e-3) or sorted(errs)
        best_err, second_err = act_errs[0], (act_errs[1] if len(act_errs) > 1 else sorted(errs)[1])
        survivors: list[HypothesisSpec] = []
        for h, err in zip(hyps, errs, strict=True):
            total = self._llr.get(h.hyp_id, 0.0) + 10.0 * (
                (err - second_err) if err <= best_err + 1e-9 else (err - best_err)
            )
            self._llr[h.hyp_id] = total
            if total <= self._tau_keep:
                self.early_accepted.add(h.hyp_id)
            if total < self._tau_del:
                survivors.append(h)
        return tuple(survivors) if survivors else (hyps[int(np.argmin(errs))],)

    def handle_online_surprise(
        self, hyps: tuple[HypothesisSpec, ...], tr: Transition,
        inducer: _SurgicalInducer | None = None, use_treg_reinduction: bool = True,
    ) -> tuple[HypothesisSpec, ...]:
        """Update scale-free conformal alarm kappa_j; trigger surgical re-induction via kappa & MI."""
        if not hyps:
            return hyps
        slot, ctx = tr.action.target_slot, tr.state.context
        pred_val = predict_transition(hyps[0], tr.state, tr.action)[0][slot]
        if slot < len(tr.next_state.slots):
            obs_m, pred_m = tr.next_state.slots[slot].pga_motor, tr.next_state.slots[slot].pga_motor.clone()
            pred_m[2] = 0.5 * pred_val
            res_t = sheaf_coboundary_residual(obs_m, pred_m, obs_m[2] * 2.0, pred_m.new_tensor(pred_val))
            is_err, norm_res = self._conformal.update(slot, float(res_t.item()))
            kappa_val = float(update_shift_alarm(
                pred_m.new_tensor(self._kappa.get(slot, 0.0)), pred_m.new_tensor(norm_res), self._gamma).item())
        else:
            is_err, norm_res = self._conformal.update(slot, (tr.next_state.features[slot] - pred_val) ** 2)
            kappa_val = self._gamma * self._kappa.get(slot, 0.0) + max(0.0, norm_res)
        self._kappa[slot] = kappa_val
        self._ctx_errors.setdefault(slot, []).append((ctx, int(is_err)))
        if not use_treg_reinduction:
            return hyps
        cur, errs_s = tuple(_maybe_cap_delta(h, tr, slot) for h in hyps), self._ctx_errors[slot]
        mi_b = 0.15 / max(1.0, math.log(len(errs_s) + 1.0))
        if kappa_val > 1.0 and binary_context_mi(errs_s) > mi_b and inducer is not None:
            return inducer.surgical_reinduce_node(cur, slot, ctx, tr)
        return cur
