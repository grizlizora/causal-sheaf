"""Exact Cayley orthogonal bivector transport & closed-form discrete Hodge decomposition."""

from __future__ import annotations

import torch


def cayley_bivector_step(
    biv_eff: torch.Tensor, x: torch.Tensor, do_m_t: torch.Tensor | None = None
) -> torch.Tensor:
    """Exact norm-preserving, time-reversible Cayley step (I - 0.5 B)^-1 (I + 0.5 B) x in FP32."""
    b_raw = biv_eff.float()
    b32 = 0.5 * (b_raw - b_raw.transpose(-1, -2))
    x32 = x.float()
    m_u: torch.Tensor | None = None
    if do_m_t is not None:
        m = do_m_t.to(device=b32.device, dtype=torch.float32)
        keep = 1.0 - m
        b32 = b32 * keep.unsqueeze(-1) * keep.unsqueeze(-2)
        m_u = m.unsqueeze(-1)
    k_c = int(b32.shape[-1])
    eye = torch.eye(k_c, device=b32.device, dtype=torch.float32)
    lhs = eye - 0.5 * b32
    rhs = x32 + 0.5 * torch.matmul(b32, x32)
    if b32.device.type == "mps":
        y: torch.Tensor = torch.linalg.solve(lhs.cpu(), rhs.cpu()).to(device=b32.device)
    else:
        y = torch.linalg.solve(lhs, rhs)
    if m_u is not None:
        y = m_u * x32 + (1.0 - m_u) * y
    return y.to(dtype=x.dtype)


def hodge_decompose_bivector(
    biv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form O(k^2) Hodge decomposition on K_k: B = B_grad(phi) + B_cyc, <B_grad, B_cyc>_F = 0."""
    b_raw = biv.float()
    b32 = 0.5 * (b_raw - b_raw.transpose(-1, -2))
    phi = b32.mean(dim=-1)
    b_grad = phi.unsqueeze(-1) - phi.unsqueeze(-2)
    b_cyc = b32 - b_grad
    return phi.to(dtype=biv.dtype), b_grad.to(dtype=biv.dtype), b_cyc.to(dtype=biv.dtype)


def cycle_reversibility_residual(biv_eff: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return ||C(-B) C(B) x - x||_inf verifying exact time-reversibility of Cayley transport."""
    fwd = cayley_bivector_step(biv_eff, x)
    rev = cayley_bivector_step(-biv_eff, fwd)
    return (rev - x).abs().max()
