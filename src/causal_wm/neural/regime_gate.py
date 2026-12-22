"""Adaptive Novelty-Growing Multi-Prototype C^1 Immune regime gate (MPS/bf16/fp16 safe)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def _sq_dists(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    return (x.unsqueeze(1) - p.unsqueeze(0)).pow(2).sum(dim=-1)


def _adaptive_coreset(x: torch.Tensor, other: torch.Tensor, max_cap: int, tol: float = 0.15) -> torch.Tensor:
    """Data-adaptive farthest-point relative-novelty prototype coreset."""
    n = int(x.shape[0])
    if n <= 16:
        return x
    if other.shape[0] > 256:
        other = other[torch.linspace(0, other.shape[0] - 1, 256, device=other.device).round().long()]
    d_other = _sq_dists(x, other).min(dim=-1).values
    first = int((x - x.mean(dim=0)).pow(2).sum(dim=-1).argmin().item())
    chosen, min_d2, limit = [first], (x - x[first]).pow(2).sum(dim=-1), min(n, max_cap)
    while len(chosen) < limit:
        best_v, best_i = (min_d2 / (min_d2 + d_other + 1e-8)).max(dim=0)
        if float(best_v.item()) <= tol:
            break
        idx = int(best_i.item())
        chosen.append(idx)
        min_d2 = torch.minimum(min_d2, (x - x[idx]).pow(2).sum(dim=-1))
    return x[torch.tensor(chosen, dtype=torch.long, device=x.device)]


def _loo_ratios(ap: torch.Tensor, sp_: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    na, ns, d_as = int(ap.shape[0]), int(sp_.shape[0]), _sq_dists(ap, sp_)
    r_a = torch.zeros(na, device=ap.device, dtype=torch.float32)
    if na >= 2:
        d_a = _sq_dists(ap, ap).fill_diagonal_(float("inf")).min(dim=-1).values
        r_a = d_a / (d_a + d_as.min(dim=-1).values + 1e-8)
    r_s = torch.ones(ns, device=sp_.device, dtype=torch.float32)
    if ns >= 2:
        d_s, d_m = _sq_dists(sp_, sp_).fill_diagonal_(float("inf")).min(dim=-1).values, d_as.min(dim=0).values
        r_s = d_m / (d_m + d_s + 1e-8)
    return r_a, r_s


def _robust_loc_scale(v: torch.Tensor) -> tuple[float, float]:
    med = float(v.median().item())
    return med, 1.4826 * float((v - med).abs().median().item())


class ImmuneRegimeGate(nn.Module):
    """Adaptive multi-prototype relative-energy gate: alpha(a_i)==0.0, C^1 smoothstep."""

    active: torch.Tensor
    anc_proto: torch.Tensor
    sup_proto: torch.Tensor
    n_anc: torch.Tensor
    n_sup: torch.Tensor
    tau_self: torch.Tensor
    delta_tau: torch.Tensor
    _SCALARS = ("active", "n_anc", "n_sup", "tau_self", "delta_tau")

    def __init__(self, d_in: int, max_protos: int = 512, novelty_tol: float = 0.15) -> None:
        super().__init__()
        self.d_in, self.max_protos, self.novelty_tol = d_in, max_protos, novelty_tol
        bufs = (
            ("active", torch.tensor(False)), ("n_anc", torch.tensor(0)), ("n_sup", torch.tensor(0)),
            ("anc_proto", torch.zeros(1, d_in)), ("sup_proto", torch.zeros(1, d_in)),
            ("tau_self", torch.tensor(0.0)), ("delta_tau", torch.tensor(1.0)),
        )
        for k, v in bufs:
            self.register_buffer(k, v)

    def reset(self) -> bool:
        self.active.fill_(False)
        self.n_anc.zero_(); self.n_sup.zero_(); self.tau_self.zero_(); self.delta_tau.fill_(1.0)  # noqa: E702
        return False

    def snapshot(self) -> dict[str, torch.Tensor]:
        return {k: getattr(self, k).detach().clone() for k in ("anc_proto", "sup_proto", *self._SCALARS)}

    def restore(self, snap: dict[str, torch.Tensor]) -> None:
        for k in ("anc_proto", "sup_proto"):
            self.register_buffer(k, snap[k].detach().clone().to(getattr(self, k)))
        for k in self._SCALARS:
            getattr(self, k).copy_(snap[k])

    def _load_from_state_dict(self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any) -> None:
        for name in ("anc_proto", "sup_proto"):
            key = prefix + name
            if key in state_dict and getattr(self, name).shape != state_dict[key].shape:
                self.register_buffer(name, torch.empty_like(state_dict[key]).to(getattr(self, name)))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _rel_energy_f32(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.reshape(-1, self.d_in).to(dtype=torch.float32)
        ap, sp_ = self.anc_proto[: int(self.n_anc.item())].to(xf), self.sup_proto[: int(self.n_sup.item())].to(xf)
        d_a, d_s = _sq_dists(xf, ap).min(dim=-1).values, _sq_dists(xf, sp_).min(dim=-1).values
        return (d_a / (d_a + d_s + 1e-8)).view(x.shape[:-1] + (1,))

    def fit_self_boundary(self, anchor_x: torch.Tensor, support_x: torch.Tensor) -> bool:
        """Fit adaptive novelty-growing multi-prototype boundary; 0.0 on all anchors."""
        a_all, s_all = (t.detach().reshape(-1, self.d_in).to(dtype=torch.float32) for t in (anchor_x, support_x))
        if not (a_all.numel() and s_all.numel() and torch.isfinite(a_all).all() and torch.isfinite(s_all).all()):
            return self.reset()
        ap = _adaptive_coreset(a_all, s_all, self.max_protos, self.novelty_tol)
        sp_ = _adaptive_coreset(s_all, a_all, self.max_protos, self.novelty_tol)
        (mu_a, sig_a), (mu_s, sig_s) = (_robust_loc_scale(v) for v in _loo_ratios(ap, sp_))
        if mu_s <= mu_a + 0.05:
            return self.reset()
        s_sum = sig_a + sig_s
        split = (mu_a * sig_s + mu_s * sig_a) / (s_sum + 1e-8) if s_sum > 1e-8 else 0.5 * (mu_a + mu_s)
        tau_self, tau_hi = min(mu_a + 0.5 * sig_a, split), max(split, mu_s - 0.5 * sig_s)
        self.register_buffer("anc_proto", ap.to(self.anc_proto))
        self.register_buffer("sup_proto", sp_.to(self.sup_proto))
        self.n_anc.fill_(int(ap.shape[0])); self.n_sup.fill_(int(sp_.shape[0]))  # noqa: E702
        r_anc_max = float(self._rel_energy_f32(a_all.to(self.anc_proto)).max().item())
        dt = self.anc_proto.dtype
        margin = 1e-2 if dt == torch.bfloat16 else (2e-3 if dt == torch.float16 else 1e-5)
        tau_safe = max(tau_self, r_anc_max + margin)
        if float(self._rel_energy_f32(s_all.to(self.anc_proto)).median().item()) <= tau_safe + 1e-3:
            return self.reset()
        self.tau_self.fill_(tau_safe); self.delta_tau.fill_(max(tau_hi - tau_safe, 1e-3)); self.active.fill_(True)  # noqa: E702
        return True

    def alpha(self, x: torch.Tensor) -> torch.Tensor:
        """Exact compactly supported C^1 smoothstep u^2(3-2u) in [0, 1]; 1.0 when inactive."""
        if not bool(self.active.item()):
            return x.new_ones(x.shape[:-1] + (1,))
        r = self._rel_energy_f32(x)
        u = ((r - self.tau_self.to(r)) / self.delta_tau.to(r).clamp_min(1e-8)).clamp(0.0, 1.0)
        return (u * u * (3.0 - 2.0 * u)).to(dtype=x.dtype)
