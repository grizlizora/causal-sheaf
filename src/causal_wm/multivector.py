"""Deterministic 2D PGA Cl(2,0,1) & Tropical Causal Sheaf primitives.

Even subalgebra basis: [s, e12, e01, e02] with e12^2 = -1, e01^2 = e02^2 = 0,
e12*e01 = -e02, e01*e12 = +e02, e12*e02 = +e01, e02*e12 = -e01.
All statistics and algebra run in FP32 on the input tensor's device (zero `.cuda()`).
"""

from __future__ import annotations

import math

import torch

_EPS = 1e-7  # FP32 machine-precision guard for sin(phi)/phi and unit-motor norm division.
_REV_SIGNS = torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=torch.float32)


def _f32(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.float32 else x.to(dtype=torch.float32)


def pga_reverse(motor: torch.Tensor) -> torch.Tensor:
    """Compute PGA reversion ~M = [s, -e12, -e01, -e02]."""
    m = _f32(motor)
    signs = _REV_SIGNS if m.device == _REV_SIGNS.device else _REV_SIGNS.to(m.device)
    return m * signs


def pga_mul(m1: torch.Tensor, m2: torch.Tensor) -> torch.Tensor:
    """Exact associative geometric product in 2D PGA Cl(2,0,1) even subalgebra."""
    s1, b1, c1, d1 = _f32(m1).unbind(dim=-1)
    s2, b2, c2, d2 = _f32(m2).unbind(dim=-1)
    return torch.stack((
        s1 * s2 - b1 * b2, s1 * b2 + b1 * s2,
        s1 * c2 + c1 * s2 + b1 * d2 - d1 * b2, s1 * d2 + d1 * s2 - b1 * c2 + c1 * b2,
    ), dim=-1)


def pga_normalize(motor: torch.Tensor) -> torch.Tensor:
    """Normalize motor M so M * ~M = 1 with canonical hemisphere s >= 0 (degenerate -> identity)."""
    m = _f32(motor)
    norm = torch.hypot(m[..., 0], m[..., 1])
    unit = m / norm.clamp_min(_EPS).unsqueeze(-1)
    unit = unit * torch.where(unit[..., 0] < 0.0, -1.0, 1.0).unsqueeze(-1)
    ident = torch.zeros_like(unit)
    ident[..., 0] = 1.0
    bad = (norm < _EPS) | (~torch.isfinite(m).all(dim=-1))
    return torch.where(bad.unsqueeze(-1), ident, unit)


def pga_motor_from_pose(
    angle: float, tx: float, ty: float, device: torch.device | None = None
) -> torch.Tensor:
    """Build exact unit motor M = T(tx, ty) * R(angle) in Cl(2,0,1)."""
    half = 0.5 * angle
    rot = torch.tensor([math.cos(half), -math.sin(half), 0.0, 0.0], dtype=torch.float32, device=device)
    trans = torch.tensor([1.0, 0.0, 0.5 * tx, 0.5 * ty], dtype=torch.float32, device=device)
    return pga_normalize(pga_mul(trans, rot))


def pga_point(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Embed 2D point (x, y) as dual PGA bivector [0, 1, -y, x]."""
    xf, yf = _f32(x), _f32(y)
    return torch.stack((torch.zeros_like(xf), torch.ones_like(xf), -yf, xf), dim=-1)


def pga_sandwich(motor: torch.Tensor, element: torch.Tensor) -> torch.Tensor:
    """Apply rigid-motion sandwich transform M * X * ~M."""
    unit = pga_normalize(motor)
    return pga_mul(pga_mul(unit, _f32(element)), pga_reverse(unit))


def pga_log(motor: torch.Tensor) -> torch.Tensor:
    """Lie logarithm log(M) -> twist [0, phi, ux, uy] on unit motor M."""
    u = pga_normalize(motor)
    phi = torch.atan2(u[..., 1], u[..., 0])
    small = phi.abs() < _EPS
    safe_sin = torch.where(small, torch.ones_like(phi), torch.sin(phi))
    scale = torch.where(small, torch.ones_like(phi), phi / safe_sin)
    return torch.stack((torch.zeros_like(phi), phi, u[..., 2] * scale, u[..., 3] * scale), dim=-1)


def pga_exp(twist: torch.Tensor) -> torch.Tensor:
    """Lie exponential exp(twist) -> exact unit motor in Cl(2,0,1)."""
    t = _f32(twist)
    phi = t[..., 1]
    small = phi.abs() < _EPS
    sinc = torch.where(small, torch.ones_like(phi), torch.sin(phi) / torch.where(small, torch.ones_like(phi), phi))
    return pga_normalize(torch.stack((torch.cos(phi), torch.sin(phi), t[..., 2] * sinc, t[..., 3] * sinc), dim=-1))


def pga_lie_residual(obs_motor: torch.Tensor, pred_motor: torch.Tensor) -> torch.Tensor:
    """Left-invariant Lie residual ||log(~M_obs * M_pred)||_2^2."""
    delta = pga_mul(pga_reverse(pga_normalize(obs_motor)), pga_normalize(pred_motor))
    return (pga_log(delta) ** 2).sum(dim=-1)


def make_causal_bivector(directed_weights: torch.Tensor) -> torch.Tensor:
    """Build skew-symmetric causal bivector B = W - W^T for 2D (N, N) or batched (..., N, N)."""
    w = _f32(directed_weights)
    if w.ndim < 2 or w.shape[-1] != w.shape[-2]:
        raise ValueError(f"Expected square (..., N, N) weight matrix, got {tuple(w.shape)}")
    eye = torch.eye(w.shape[-1], device=w.device, dtype=torch.bool)
    return (w - w.transpose(-1, -2)).masked_fill(eye, 0.0)


def do_surgery(
    adj: torch.Tensor, sigma_sq: torch.Tensor, target_slot: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pearl do(X_k = x) graph mutilation: cut incoming Pa(k)->k, keep outgoing, sigma_k^2=0."""
    adj_f, sig_f = _f32(adj).clone(), _f32(sigma_sq).clone()
    if adj_f.ndim < 2 or adj_f.shape[-1] != adj_f.shape[-2]:
        raise ValueError(f"Expected square adjacency (..., N, N), got {tuple(adj_f.shape)}")
    n = adj_f.shape[-1]
    if not (0 <= target_slot < n):
        raise IndexError(f"target_slot {target_slot} out of range for N={n}")
    adj_f[..., :, target_slot] = 0.0
    sig_f[..., target_slot] = 0.0
    return adj_f, make_causal_bivector(adj_f), sig_f


def sheaf_coboundary_residual(
    obs_motor: torch.Tensor, pred_motor: torch.Tensor,
    obs_scalar: torch.Tensor, pred_scalar: torch.Tensor,
) -> torch.Tensor:
    """Combined geometric + scalar sheaf coboundary residual delta_j^(h)."""
    return pga_lie_residual(obs_motor, pred_motor) + (_f32(obs_scalar) - _f32(pred_scalar)) ** 2


def update_shift_alarm(kappa: torch.Tensor, min_residual: torch.Tensor, gamma: float) -> torch.Tensor:
    """Cumulative mechanism-shift alarm kappa(t+1) = gamma * kappa(t) + min_m delta^(m)."""
    if not (0.0 < gamma < 1.0):
        raise ValueError(f"Allostatic decay gamma must lie in (0, 1), got {gamma}")
    return gamma * _f32(kappa) + _f32(min_residual).clamp_min(0.0)
