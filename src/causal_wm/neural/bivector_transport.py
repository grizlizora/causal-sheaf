"""Per-timestep causal bivector transport, epistemic precision weighting & do_mask pooling."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import causal_wm.neural.cycle_bridge as cb
from causal_wm.neural.cayley_hodge import cayley_bivector_step


def init_out_fast(d_model: int, d_slot: int, fast_rank: int) -> tuple[nn.Parameter, nn.Parameter, nn.Parameter]:
    """Zero-initialized low-rank output fast parameters (exact identity before adaptation)."""
    r_out = min(fast_rank, d_model)
    fa = nn.Parameter(torch.zeros(r_out, d_slot, dtype=torch.float32))
    fb = torch.empty(d_model, r_out, dtype=torch.float32)
    nn.init.orthogonal_(fb)
    return fa, nn.Parameter(fb), nn.Parameter(torch.zeros(d_model, dtype=torch.float32))


def project_output_delta(layer: Any, p_d: torch.Tensor, gx: torch.Tensor) -> torch.Tensor:
    """Project pooled slot delta to d_model with ImmuneRegimeGate-gated out_fast residual."""
    base: torch.Tensor = layer.out_proj(p_d.to(dtype=layer.out_proj.weight.dtype))
    if bool(layer.transition.regime_gate.active.item()):
        alpha_g = layer.transition.regime_gate.alpha(gx).squeeze(2).to(dtype=base.dtype)
        pf = p_d.to(dtype=layer.out_fa.dtype)
        delta = F.linear(F.linear(pf, layer.out_fa), layer.out_fb, layer.out_fbias).to(dtype=base.dtype)
        base = base + alpha_g * delta
    out: torch.Tensor = layer.gate * base
    return out


def gather_slot_mask_3d(
    mask: torch.Tensor | None, idx_t: torch.Tensor, n_slots: int, dt: torch.dtype
) -> torch.Tensor | None:
    """Gather a 1D/2D/3D slot mask at per-timestep indices idx_t [B, T, k_c] (supports B=1 broadcast)."""
    if mask is None:
        return None
    b, t_len, k_c = idx_t.shape
    m = mask.to(device=idx_t.device, dtype=dt)
    if m.shape[-1] == n_slots:
        if m.ndim == 1:
            m = m.view(1, 1, n_slots).expand(b, t_len, -1)
        elif m.ndim == 2:
            m = m.unsqueeze(1).expand(b, t_len, -1)
        elif m.ndim == 3 and (m.shape[0] == 1 or m.shape[1] == 1):
            m = m.expand(b, t_len, -1)
        return torch.gather(m, dim=2, index=idx_t)
    if m.ndim == 1:
        m = m.view(1, 1, -1).expand(b, t_len, -1)
    elif m.ndim == 2:
        m = m.unsqueeze(1).expand(b, t_len, -1)
    elif m.ndim == 3 and (m.shape[0] == 1 or m.shape[1] == 1):
        m = m.expand(b, t_len, -1)
    if m.shape[-1] < k_c:
        m = F.pad(m, (0, k_c - m.shape[-1]))
    elif m.shape[-1] > k_c:
        m = m[:, :, :k_c]
    return m


def coupled_bivector_transport(
    layer: Any, active: torch.Tensor, next_act: torch.Tensor,
    idx_t: torch.Tensor, do_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Per-timestep skew-symmetric bivector transport + epistemic precision head (zero future leak)."""
    k_c = active.shape[2]
    a_dt = active.to(dtype=layer.biv_q.weight.dtype)
    q32, k32 = layer.biv_q(a_dt).float(), layer.biv_k(a_dt).float()
    w_t = (torch.matmul(q32, k32.transpose(-1, -2)) / math.sqrt(float(layer.d_slot))).to(dtype=a_dt.dtype)
    eye = torch.eye(k_c, device=w_t.device, dtype=w_t.dtype).view(1, 1, k_c, k_c)
    w_t = w_t * (1.0 - eye)
    m_t = gather_slot_mask_3d(do_mask, idx_t, layer.n_slots, w_t.dtype)
    if m_t is not None:
        w_t = w_t * (1.0 - m_t.unsqueeze(2))
    biv_t = w_t - w_t.transpose(-1, -2)
    biv_eff = torch.tanh(biv_t) / math.sqrt(float(max(k_c, 1)))
    n_b = next_act.to(dtype=biv_eff.dtype)
    coupled = cayley_bivector_step(biv_eff, n_b, do_m_t=m_t).to(dtype=next_act.dtype)
    epist_t = F.softplus(layer.var_head(coupled.to(dtype=layer.var_head.weight.dtype))).squeeze(-1)
    if m_t is not None:
        epist_t = epist_t * (1.0 - m_t.to(dtype=epist_t.dtype))
    return biv_t, coupled, epist_t, m_t


def gate_features(layer: Any, h3: torch.Tensor, action_emb: torch.Tensor | None) -> torch.Tensor:
    """Compact pre-SimNorm slot features [B, T, 1, d_slot + action_dim] for CoWFastLinear.regime_gate."""
    v3 = layer.grounder.val_proj(h3.to(dtype=layer.grounder.val_proj.weight.dtype)).unsqueeze(2)
    return cb.concat_action_to_slots(v3, action_emb, layer.action_dim)


def apply_synth_epistemic(
    layer: Any, epist_t: torch.Tensor, idx_t: torch.Tensor, m_t: torch.Tensor | None
) -> torch.Tensor:
    """Apply Joseph-form latent-confounder variance update to all timesteps before residual pooling."""
    b_sz, t_len, k_c = epist_t.shape
    ep_j: torch.Tensor = layer.synthesizer.joseph_variance_update(
        epist_t.reshape(b_sz * t_len, k_c), active_idx=idx_t.reshape(b_sz * t_len, k_c)
    ).view(b_sz, t_len, k_c)
    return ep_j if m_t is None else ep_j * (1.0 - m_t.to(dtype=ep_j.dtype))


def pool_coupled_residual(
    tok_sal: torch.Tensor, active: torch.Tensor, coupled: torch.Tensor,
    epist_t: torch.Tensor, do_m_t: torch.Tensor | None, idx_t: torch.Tensor,
    n_slots: int, invariant_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precision-weighted, do_mask & invariant_mask protected causal pooling (0 duplicate transition!)."""
    rel = (1.0 / (1.0 + epist_t.to(dtype=coupled.dtype))).unsqueeze(-1)
    raw_delta = rel * (coupled - active)
    if do_m_t is not None:
        raw_delta = raw_delta * (1.0 - do_m_t.to(dtype=raw_delta.dtype).unsqueeze(-1))
    inv_m = gather_slot_mask_3d(invariant_mask, idx_t, n_slots, raw_delta.dtype)
    d_free, _ = cb.invariant_locked_residual(raw_delta, inv_m)
    w_s = torch.gather(tok_sal, dim=2, index=idx_t)
    w_tok = (w_s / w_s.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(dtype=d_free.dtype).unsqueeze(-1)
    return (d_free * w_tok).sum(dim=2), ((active + d_free) * w_tok).sum(dim=2)
