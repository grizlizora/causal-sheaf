"""Power-of-2 equilibration, surgical row repair, robust MAD whitening & BAR overlap."""

from __future__ import annotations

import torch


def pow2_row_equilibrate(h64: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact power-of-2 row scaling preserving right nullspace ker(D_R H) = ker(H) with 0 mantissa loss."""
    row_max = h64.abs().amax(dim=-1)
    _, exp = torch.frexp(row_max)
    ones = torch.ones_like(row_max)
    scale = torch.where(row_max > 0.0, torch.ldexp(ones, -exp), ones)
    return h64 * scale.unsqueeze(-1), scale


def pow2_col_equilibrated_tikhonov(h64: torch.Tensor, mu: float = 1e4) -> torch.Tensor:
    """Power-of-2 column-equilibrated FP64 Tikhonov Gram inverse with eigenvalues strictly in (0, 1]."""
    d_in = int(h64.shape[-1])
    eye = torch.eye(d_in, dtype=torch.float64, device=h64.device)
    if h64.numel() == 0 or not bool(torch.isfinite(h64).all()):
        return eye
    col_max = h64.abs().amax(dim=0)
    _, exp = torch.frexp(col_max)
    ones = torch.ones_like(col_max)
    c_inv = torch.where(col_max > 0.0, torch.ldexp(ones, -exp), ones)
    h_eq = h64 * c_inv.unsqueeze(0)
    g_eq = h_eq.T @ h_eq
    s = max(float(torch.trace(g_eq).item()) / float(max(d_in, 1)), 1e-12)
    inv_eq = torch.linalg.inv(eye + (mu / s) * g_eq)
    p_raw = (c_inv.unsqueeze(1) * inv_eq) * c_inv.unsqueeze(0)
    p_sym = 0.5 * (p_raw + p_raw.T)
    max_eig = float(torch.linalg.eigvalsh(p_sym)[-1].item())
    out: torch.Tensor = p_sym / max(max_eig, 1.0)
    return out


def surgical_row_repair(
    delta: torch.Tensor, row_drift: torch.Tensor, anchor_tol: float
) -> torch.Tensor:
    """Scale ONLY violating rows j where row_drift[j] > anchor_tol; leave compliant rows untouched."""
    rd = row_drift.to(device=delta.device, dtype=torch.float32)
    tol = float(anchor_tol)
    s = torch.where(rd > tol, (0.9 * tol) / rd.clamp_min(1e-12), torch.ones_like(rd))
    shape = (-1,) + (1,) * (delta.ndim - 1)
    return delta * s.view(shape).to(dtype=delta.dtype)


def robust_inv_scale(a_all: torch.Tensor) -> torch.Tensor:
    """Per-dim MAD inverse scale normalized to mean=1.0 (identity on isotropic data)."""
    a32 = a_all.detach().to(dtype=torch.float32)
    d_in = int(a32.shape[-1])
    if int(a32.shape[0]) < 4:
        return torch.ones(d_in, dtype=torch.float32, device=a32.device)
    med = a32.median(dim=0).values
    mad = 1.4826 * (a32 - med).abs().median(dim=0).values
    med_scale = float(mad.median().item())
    if med_scale < 1e-6:
        pos = mad[mad > 1e-6]
        med_scale = float(pos.median().item()) if int(pos.numel()) > 0 else 1.0
    lo = max(0.1 * med_scale, 1e-3)
    hi = 10.0 * max(med_scale, 1e-3)
    inv = 1.0 / mad.clamp(min=lo, max=hi)
    return inv / inv.mean().clamp_min(1e-8)


def bar_overlap(d_a: torch.Tensor, d_s: torch.Tensor) -> float:
    """Exact Bennett Acceptance Ratio phase-space overlap O_BAR in [0, 1] via 32-step bisection."""
    if d_a.numel() == 0 or d_s.numel() == 0:
        return 0.0
    a = (d_a.detach().cpu() if d_a.device.type == "mps" else d_a.detach()).to(dtype=torch.float64).reshape(-1)
    b = (d_s.detach().cpu() if d_s.device.type == "mps" else d_s.detach()).to(dtype=torch.float64).reshape(-1)
    da, ds = (a, b) if float(a.mean().item()) <= float(b.mean().item()) else (b, a)
    lo = float(min(da.min().item(), ds.min().item())) - 20.0
    hi = float(max(da.max().item(), ds.max().item())) + 20.0
    lhs = rhs = 0.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        lhs = float(torch.sigmoid(da - mid).mean().item())
        rhs = float(torch.sigmoid(mid - ds).mean().item())
        if lhs > rhs:
            lo = mid
        else:
            hi = mid
    return float(max(0.0, min(1.0, lhs + rhs)))


def sq_dists(x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Pairwise squared Euclidean distances [N, M] between row vectors."""
    return (x.unsqueeze(1) - p.unsqueeze(0)).pow(2).sum(dim=-1)


def adaptive_coreset_idx(
    x: torch.Tensor, other: torch.Tensor, max_cap: int, tol: float = 0.15
) -> torch.Tensor:
    """Data-adaptive farthest-point relative-novelty prototype indices."""
    n = int(x.shape[0])
    if n <= 16:
        return torch.arange(n, dtype=torch.long, device=x.device)
    if other.shape[0] > 256:
        other = other[torch.linspace(0, other.shape[0] - 1, 256, device=other.device).round().long()]
    d_other = sq_dists(x, other).min(dim=-1).values
    first = int((x - x.mean(dim=0)).pow(2).sum(dim=-1).argmin().item())
    chosen, min_d2, limit = [first], (x - x[first]).pow(2).sum(dim=-1), min(n, max_cap)
    while len(chosen) < limit:
        best_v, best_i = (min_d2 / (min_d2 + d_other + 1e-8)).max(dim=0)
        if float(best_v.item()) <= tol:
            break
        idx = int(best_i.item())
        chosen.append(idx)
        min_d2 = torch.minimum(min_d2, (x - x[idx]).pow(2).sum(dim=-1))
    return torch.tensor(chosen, dtype=torch.long, device=x.device)
