"""Bidirectional cycle-consistency g(f(h)) ~ h (500x smaller einsum) & Invariant-Locked Residual."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CycleUngrounder(nn.Module):
    """Full-rank decoder g: [B, T, N, d_slot] -> [B, T, D] using fused [N, D, d_slot] einsum."""

    def __init__(self, d_model: int, n_slots: int, d_slot: int) -> None:
        super().__init__()
        self.d_model, self.n_slots, self.d_slot = d_model, n_slots, d_slot
        self.slot_proj = nn.Linear(d_slot, d_model, bias=False)
        self.slot_mix = nn.Parameter(torch.empty(n_slots, d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        nn.init.orthogonal_(self.slot_proj.weight)
        nn.init.normal_(self.slot_mix, mean=0.0, std=1.0 / (float(n_slots) ** 0.5))

    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        """Decode [B, T, N, d_slot] -> [B, T, D] without materializing [B, T, N, D] (500x smaller)."""
        in_dtype = slots.dtype
        w_eff = self.slot_mix.float().unsqueeze(-1) * self.slot_proj.weight.float().unsqueeze(0)
        out: torch.Tensor = torch.einsum("btnd,nod->bto", slots.float(), w_eff) + self.bias.float()
        return out.to(dtype=in_dtype)


def cycle_consistency_loss(
    h: torch.Tensor,
    slots: torch.Tensor,
    ungrounder: CycleUngrounder,
    grounder: nn.Module | None = None,
) -> torch.Tensor:
    """Normalized FP32 bidirectional cycle loss L_cyc(g(f(h)), h) + 0.5 * L_inv(f(g(s)), s)."""
    h32 = h.to(dtype=torch.float32)
    h_rec = ungrounder(slots)
    var_h = h32.var(unbiased=False).clamp_min(1e-4)
    l_cyc = F.mse_loss(h_rec.to(dtype=torch.float32), h32) / var_h
    if grounder is None:
        return l_cyc
    s32 = slots.to(dtype=torch.float32)
    s_rec: torch.Tensor = grounder(h_rec)
    var_s = s32.var(unbiased=False).clamp_min(1e-4)
    l_inv = F.mse_loss(s_rec.to(dtype=torch.float32), s32) / var_s
    return l_cyc + 0.5 * l_inv


def invariant_locked_residual(
    delta_s: torch.Tensor, invariant_mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose update into free (1 - m) * delta_s & locked m * delta_s (safe for 1D/2D/3D masks)."""
    if invariant_mask is None:
        return delta_s, torch.zeros_like(delta_s)
    m = invariant_mask.to(device=delta_s.device, dtype=delta_s.dtype).clamp(0.0, 1.0)
    if m.ndim == 1:
        m = m.view((1,) * (delta_s.ndim - 2) + (m.shape[0], 1))
    elif m.ndim == 2:
        m = m.view(m.shape[0], 1, m.shape[1], 1) if delta_s.ndim == 4 else m.unsqueeze(-1)
    elif m.ndim == 3:
        m = m.unsqueeze(-1)
    return (1.0 - m) * delta_s, m * delta_s


def detect_invariant_mask(residuals: torch.Tensor, tol_scale: float = 0.35) -> torch.Tensor:
    """Adaptively mark low-residual slots as locked invariants (1.0); supports 2D/3D/4D residuals."""
    r = residuals.detach().to(dtype=torch.float32)
    if r.ndim == 2:
        rms = torch.sqrt((r ** 2).mean(dim=0))
    elif r.ndim == 3:
        rms = torch.sqrt((r ** 2).mean(dim=(0, -1)))
    elif r.ndim == 4:
        rms = torch.sqrt((r ** 2).mean(dim=(0, 1, -1)))
    else:
        raise ValueError(f"Expected 2D/3D/4D residuals, got {tuple(r.shape)}")
    med = float(torch.quantile(rms, 0.5).item())
    ref = med if med >= 1e-6 else float(rms.mean().item())
    if ref < 1e-6:
        return torch.ones_like(rms)
    return (rms <= tol_scale * ref).to(dtype=torch.float32)


def concat_action_to_slots(
    active: torch.Tensor, action_emb: torch.Tensor | None, action_dim: int
) -> torch.Tensor:
    """Append action_emb [B, A] or [B, T, A] to active slots [B, T, k_act, d_slot]."""
    if action_dim == 0:
        return active
    b, t, k_act, _ = active.shape
    if action_emb is None:
        return torch.cat((active, active.new_zeros((b, t, k_act, action_dim))), dim=-1)
    a = action_emb.to(device=active.device, dtype=active.dtype)
    a3 = a.unsqueeze(1) if a.ndim == 2 else a
    return torch.cat((active, a3.unsqueeze(2).expand(b, t, k_act, action_dim)), dim=-1)


def align_slot_ids(
    sids: torch.Tensor, idx: torch.Tensor, b_size: int, dev: torch.device, dt: torch.dtype
) -> torch.Tensor:
    """Build [B, k_act, k_adapt] match matrix aligning active slot IDs to stored global slot IDs."""
    idx_2d = idx.unsqueeze(0).expand(b_size, -1) if idx.ndim == 1 else idx
    return (idx_2d.to(device=dev).unsqueeze(-1) == sids.to(device=dev).view(1, 1, -1)).to(dtype=dt)


def map_slot_weights(
    sw: torch.Tensor, sids: torch.Tensor, active_idx: torch.Tensor | None,
    k_act: int, b_size: int, dev: torch.device, dt: torch.dtype,
) -> torch.Tensor:
    """Map stored per-slot weights onto current active_idx by global slot ID."""
    sw_d = sw.to(device=dev, dtype=dt)
    if active_idx is not None:
        return (align_slot_ids(sids, active_idx, b_size, dev, dt) * sw_d.view(1, 1, -1)).sum(dim=-1)
    out = torch.zeros((b_size, k_act), device=dev, dtype=dt)
    n_c = min(k_act, int(sw_d.numel()))
    out[:, :n_c] = sw_d[:n_c].unsqueeze(0)
    return out
