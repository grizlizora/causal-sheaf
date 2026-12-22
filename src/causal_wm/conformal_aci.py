"""Scale-free Mondrian Conformal ACI + MSE-optimal Horvitz-Thompson clipping (pure NumPy)."""

from __future__ import annotations

import math

import numpy as np


def mse_optimal_e_clip(propensities: np.ndarray, losses: np.ndarray) -> float:
    """Analytical Bias^2(c) + Var(c) minimizer over 32-point geomspace [1e-3, 0.5]."""
    p = np.asarray(propensities, dtype=np.float64).ravel()
    ell = np.asarray(losses, dtype=np.float64).ravel()
    if p.size < 4 or ell.size != p.size:
        return 0.05
    p_s = np.clip(p, 1e-6, 1.0)
    p_sum = max(float(np.sum(p_s)), 1e-12)
    mu = float(np.sum(ell)) / p_sum
    m2 = max(float(np.sum(ell * ell)) / p_sum, mu * mu)
    grid = np.geomspace(1e-3, 0.5, 32)
    best_c, best_mse, n = 0.05, float("inf"), float(p_s.size)
    for c in grid:
        m = np.maximum(p_s, float(c))
        bias = mu * float(np.mean(p_s / m - 1.0))
        var = float(np.sum(np.maximum(p_s * m2 - (p_s * mu) ** 2, 0.0) / (m * m))) / (n * n)
        mse = bias * bias + var
        if mse < best_mse:
            best_mse, best_c = mse, float(c)
    return best_c


def ess_matched_gamma(weights: np.ndarray, gamma_0: float = 0.05) -> float:
    """Effective-sample-size matched ACI learning rate clipped to [0.008, 0.15]."""
    w = np.abs(np.asarray(weights, dtype=np.float64).ravel())
    if w.size == 0 or float(w.sum()) <= 1e-12:
        return float(np.clip(gamma_0, 0.008, 0.15))
    ess = float((w.sum() ** 2) / max(float(np.sum(w * w)), 1e-12))
    ess_ratio = ess / float(w.size)
    return float(np.clip(gamma_0 * math.sqrt(max(ess_ratio, 0.1)), 0.008, 0.15))


def binary_context_mi(records: list[tuple[int, int]]) -> float:
    """Empirical mutual information I(error; context) in nats (zero magic thresholds)."""
    n, contexts = len(records), {c for c, _ in records}
    if n < 2 or len(contexts) < 2:
        return 0.0
    mi = 0.0
    for c in contexts:
        pc = sum(1 for cc, _ in records if cc == c) / n
        for e in (0, 1):
            pe = sum(1 for _, ee in records if ee == e) / n
            pce = sum(1 for cc, ee in records if cc == c and ee == e) / n
            if pce > 0.0 and pc > 0.0 and pe > 0.0:
                mi += pce * math.log(pce / (pc * pe))
    return mi


class ScaleFreeConformalMonitor:
    """Per-slot Mondrian conformal quantile & MAD-normalized HT-ACI surprise monitor."""

    def __init__(self, alpha_target: float = 0.1, gamma_0: float = 0.05, window: int = 64) -> None:
        self.alpha_target = alpha_target
        self.gamma_0 = gamma_0
        self.window = window
        self._mu0: dict[int, float] = {}
        self._sig0: dict[int, float] = {}
        self._floor: dict[int, float] = {}
        self._res: dict[int, list[float]] = {}
        self._alpha: dict[int, float] = {}
        self._weights: dict[int, list[float]] = {}

    def reset(self) -> None:
        for d in (self._mu0, self._sig0, self._floor, self._res, self._alpha, self._weights):
            d.clear()

    def seed_slot(self, slot: int, residuals: list[float], feature_scale: float) -> None:
        """Freeze robust baseline (mu0, sig0, base_floor) and support residuals for slot."""
        arr = np.asarray(residuals, dtype=np.float64) if residuals else np.array([0.0], dtype=np.float64)
        mu0 = float(np.median(arr))
        sig0 = 1.4826 * float(np.median(np.abs(arr - mu0)))
        self._mu0[slot] = mu0
        self._sig0[slot] = sig0
        self._floor[slot] = max(1e-8, (0.05 * max(float(feature_scale), 1e-4)) ** 2)
        seeded = [float(v) for v in arr[-self.window :]]
        self._res[slot] = seeded
        self._alpha[slot] = self.alpha_target
        self._weights[slot] = [1.0] * len(seeded)

    def threshold(self, slot: int) -> float:
        """Return Mondrian finite-sample (n+1)/n conformal quantile floored at base_floor."""
        hist = self._res.get(slot)
        if not hist:
            return 0.25
        vals = np.sort(np.asarray(hist, dtype=np.float64))
        n = int(vals.size)
        a_t = float(np.clip(self._alpha.get(slot, self.alpha_target), 1e-3, 0.999))
        idx = min(n - 1, max(0, math.ceil((n + 1) * (1.0 - a_t)) - 1))
        return max(self._floor.get(slot, 1e-8), float(vals[idx]))

    def update(self, slot: int, res_v: float, propensity: float = 1.0) -> tuple[bool, float]:
        """Score online residual via conformal threshold & update alpha_t with HT-ACI."""
        val = float(res_v)
        if not math.isfinite(val):
            return True, 0.0
        thr = self.threshold(slot)
        is_err = val > thr
        mu0, sig0 = self._mu0.get(slot, 0.0), self._sig0.get(slot, 0.0)
        norm_res = max(0.0, (val - mu0) / max(sig0, thr, 1e-8))
        ws = self._weights.setdefault(slot, [])
        ws.append(1.0 / max(float(propensity), 0.05))
        if len(ws) > self.window:
            del ws[: -self.window]
        gamma_eff = ess_matched_gamma(np.asarray(ws, dtype=np.float64), self.gamma_0)
        a_prev = self._alpha.get(slot, self.alpha_target)
        a_next = a_prev + gamma_eff * (self.alpha_target - (1.0 if is_err else 0.0))
        self._alpha[slot] = float(np.clip(a_next, 0.01, 0.5))
        hist = self._res.setdefault(slot, [])
        hist.append(val)
        if len(hist) > self.window:
            del hist[: -self.window]
        return is_err, norm_res
