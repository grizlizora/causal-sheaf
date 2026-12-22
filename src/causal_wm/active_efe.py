"""Causal Expected Free Energy (EFE) Active Prober wired to live state.bivector, sig & HT risk."""

from __future__ import annotations

import numpy as np

from causal_wm.causal_graph import do_surgery_probe_mask
from causal_wm.conformal_aci import mse_optimal_e_clip
from causal_wm.contracts import Action, HypothesisSpec, WorldState
from causal_wm.mechanism_sim import predict_transition
from causal_wm.registry import GOVERNORS
from causal_wm.version_space import solve_ess_beta

_OBS_NOISE_SQ = 0.05  # Natural Gaussian observation variance floor for kernel MI in nats.


@GOVERNORS.register("causal_efe")
class CausalEfeProber:
    """Selects safe do(a) minimizing G_gamma(a) = PragmaticRisk(a) - (1/gamma)*I_net(S'; H)."""

    def __init__(self, beta_0: float = 1.0, tau_safe: float = 0.5) -> None:
        self._beta_0 = beta_0
        self._tau_safe = tau_safe
        self.precision: float = 1.0 / beta_0
        self.last_sig_mask: np.ndarray | None = None
        self.last_biv_flux: float = 0.0
        self.last_propensity: float = 1.0
        self._prop_hist: list[float] = []
        self._loss_hist: list[float] = []
        self.ht_risk_est: float = 0.0

    def reset(self) -> None:
        """Reset per-episode allostatic precision, probe diagnostics, and HT risk state."""
        self.precision = 1.0 / self._beta_0
        self.last_sig_mask = None
        self.last_biv_flux = 0.0
        self.last_propensity = 1.0
        self._prop_hist.clear()
        self._loss_hist.clear()
        self.ht_risk_est = 0.0

    def evaluate_probe(
        self, hyps: tuple[HypothesisSpec, ...], state: WorldState, action: Action
    ) -> tuple[float, float, float]:
        """Compute (epistemic_mi_nats, pragmatic_risk, max_fail_risk) via state.bivector & sig."""
        if len(hyps) <= 1:
            return 0.0, 0.0, 0.0
        n = len(state.features)
        weights = solve_ess_beta(np.array([h.log_posterior for h in hyps], dtype=np.float64))
        if action.kind == "do":
            biv_flux, sig_mask = do_surgery_probe_mask(hyps, n, action.target_slot, state.bivector)
            self.last_sig_mask, self.last_biv_flux = sig_mask, biv_flux
            if biv_flux < 1e-6:
                return 0.0, 0.0, 0.0
        else:
            sig_mask = np.ones(n, dtype=np.float64)
        preds: list[np.ndarray] = []
        prag_risks: list[float] = []
        fail_risks: list[float] = []
        for h in hyps:
            nxt, rew, trap = predict_transition(h, state, action)
            preds.append(np.array(nxt, dtype=np.float64))
            fail = 1.0 if trap else 0.0
            fail_risks.append(fail)
            prag_risks.append(fail + 0.02 * max(0.0, 1.0 - rew))
        mat = np.stack(preds, axis=0)
        sq_dists = np.sum(sig_mask[None, None, :] * (mat[:, None, :] - mat[None, :, :]) ** 2, axis=-1)
        kernel = np.exp(-0.5 * sq_dists / _OBS_NOISE_SQ)
        mix = np.clip(kernel @ weights, 1e-12, 1.0)
        mi_nats = float(-np.dot(weights, np.log(mix)))
        prag_risk = float(np.dot(weights, np.array(prag_risks, dtype=np.float64)))
        return mi_nats, prag_risk, max(fail_risks)

    def score_efe(self, pragmatic_risk: float, net_mi: float) -> float:
        """Allostatic precision-scaled Causal EFE: higher precision sharpens pragmatic focus."""
        return pragmatic_risk - (net_mi / max(self.precision, 1e-4))

    def select_probe(
        self,
        hyps: tuple[HypothesisSpec, ...],
        anchor_states: tuple[WorldState, ...],
        probe_actions: tuple[Action, ...],
    ) -> tuple[WorldState, Action, float] | None:
        """Choose safest informative (state, do(action)) pair minimizing precision-scaled EFE."""
        if len(hyps) <= 1 or not probe_actions or not anchor_states:
            return None
        w_all = solve_ess_beta(np.array([h.log_posterior for h in hyps], dtype=np.float64))
        hyps = tuple(h for h, w in zip(hyps, w_all, strict=True) if w >= 1e-3)
        if len(hyps) <= 1:
            return None
        scored: list[tuple[float, float, WorldState, Action]] = []
        for st in anchor_states:
            noop = Action("step", hyps[0].target_slot, 0.0)
            base_mi, _, _ = self.evaluate_probe(hyps, st, noop)
            for act in probe_actions:
                mi, prag_risk, max_risk = self.evaluate_probe(hyps, st, act)
                net_mi = max(0.0, mi - base_mi)
                if max_risk >= self._tau_safe:
                    continue
                scored.append((self.score_efe(prag_risk, net_mi), net_mi, st, act))
        if not scored:
            return None
        g_arr = np.array([item[0] for item in scored], dtype=np.float64)
        min_g = float(np.min(g_arr))
        probs = np.exp(np.clip(-self.precision * (g_arr - min_g), -60.0, 0.0))
        probs /= float(np.sum(probs))
        self.precision = 1.0 / max(self._beta_0 + float(np.dot(probs, g_arr)) - min_g, 1e-4)
        best_idx = min(
            range(len(scored)),
            key=lambda i: (round(scored[i][0], 9), scored[i][3].target_slot, -scored[i][3].value),
        )
        best = scored[best_idx]
        if best[1] <= 1e-6:
            return None
        self.last_propensity = float(probs[best_idx])
        return (best[2], best[3], best[1])

    def observe_probe_outcome(self, loss: float) -> float:
        """Update clipped Horvitz-Thompson risk estimator with MSE-optimal propensity clip."""
        self._prop_hist.append(max(float(self.last_propensity), 1e-6))
        self._loss_hist.append(float(loss))
        p_arr = np.asarray(self._prop_hist, dtype=np.float64)
        l_arr = np.asarray(self._loss_hist, dtype=np.float64)
        c_star = mse_optimal_e_clip(p_arr, l_arr)
        self.ht_risk_est = float(np.mean(l_arr / np.maximum(p_arr, c_star)))
        return c_star
