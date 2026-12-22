"""Raw hidden-state -> object/concept slots with SimNorm, causal pooling & FP32 SIGReg anti-collapse."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def simnorm(x: torch.Tensor, groups: int = 4) -> torch.Tensor:
    """TD-MPC2 simplex normalization (guards d_last // g >= 2 to prevent all-1.0 collapse)."""
    d_last = x.shape[-1]
    g = math.gcd(d_last, max(groups, 1))
    if g <= 1 or (d_last // g) < 2:
        return F.layer_norm(x, (d_last,))
    shape = x.shape[:-1] + (g, d_last // g)
    return F.softmax(x.reshape(shape), dim=-1).reshape(x.shape)


def effective_rank(slots: torch.Tensor) -> torch.Tensor:
    """Centered RankMe effective rank in FP32 (SimNorm-compatible): ~1.0 on collapsed, up to D on isotropic."""
    z = slots.reshape(-1, slots.shape[-1]).to(dtype=torch.float32)
    if z.numel() == 0 or not bool(torch.isfinite(z).all()):
        return torch.tensor(1.0, dtype=torch.float32, device=z.device)
    zc = z - z.mean(dim=0, keepdim=True)
    try:
        svals = torch.linalg.svdvals(zc.cpu() if zc.device.type == "mps" else zc).to(device=z.device)
    except RuntimeError:
        return torch.tensor(1.0, dtype=torch.float32, device=z.device)
    total = svals.sum()
    if float(total.item()) < 1e-8:
        return torch.tensor(1.0, dtype=torch.float32, device=z.device)
    p = (svals / total).clamp_min(1e-12)
    return torch.exp(-(p * torch.log(p)).sum())


def anti_collapse_loss(slots: torch.Tensor, simnorm_groups: int = 4) -> torch.Tensor:
    """FP32 SIGReg-style isotropic variance (simplex-matched) + off-diagonal decorrelation + RankMe."""
    z = slots.reshape(-1, slots.shape[-1]).to(dtype=torch.float32)
    n_samples, d = z.shape
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / float(max(n_samples - 1, 1))
    g = math.gcd(d, max(simnorm_groups, 1))
    g_size = d // g if g > 1 else 1
    target_std = (
        math.sqrt(float(g_size - 1) / float(g_size * g_size * (g_size + 1)))
        if g_size > 1
        else 1.0 / math.sqrt(float(d))
    )
    stds = torch.sqrt(cov.diag().clamp_min(1e-8))
    var_loss = F.relu(target_std - stds).pow(2).mean()
    off_diag = cov - torch.diag(cov.diag())
    cov_loss = (off_diag ** 2).mean()
    rank_deficit = (1.0 - effective_rank(z) / float(d)).clamp_min(0.0)
    return var_loss + cov_loss + 0.25 * rank_deficit


class SlotConceptGrounder(nn.Module):
    """Projects hidden_states [B, T, D] -> normalized object/concept slots [B, T, N, d_slot]."""

    def __init__(self, d_model: int, n_slots: int, d_slot: int, simnorm_groups: int = 4) -> None:
        super().__init__()
        self.d_model, self.n_slots, self.d_slot, self._groups = d_model, n_slots, d_slot, simnorm_groups
        self.key_proj = nn.Linear(d_model, d_slot, bias=False)
        self.val_proj = nn.Linear(d_model, d_slot, bias=False)
        self.slot_gate_proj = nn.Linear(d_model, n_slots, bias=False)
        self.slot_queries = nn.Parameter(torch.empty(n_slots, d_slot))
        self.slot_basis = nn.Parameter(torch.empty(n_slots, d_slot))
        self.out_norm = nn.LayerNorm(d_slot)
        nn.init.orthogonal_(self.slot_queries)
        nn.init.orthogonal_(self.slot_basis)
        if n_slots == d_model:
            nn.init.eye_(self.slot_gate_proj.weight)
        else:
            nn.init.orthogonal_(self.slot_gate_proj.weight)

    def causal_token_saliency(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Strictly causal per-token slot saliency [B, T, N] depending only on tokens <= t."""
        h = hidden_states.to(dtype=self.slot_gate_proj.weight.dtype)
        gates: torch.Tensor = self.slot_gate_proj(h)  # [B, T, N]
        if gates.shape[1] == 1:
            return gates.abs()
        diff = (gates[:, 1:] - gates[:, :-1]).abs()
        return torch.cat((gates[:, :1].abs(), diff), dim=1)

    def slot_saliency(self, hidden_states: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """Compute per-slot causal saliency [B, N] from temporal gate delta or spatial contrast."""
        h = hidden_states.to(dtype=self.slot_gate_proj.weight.dtype)
        gates: torch.Tensor = self.slot_gate_proj(h)  # [B, T, N]
        if hidden_states.shape[1] > 1:
            g_diff: torch.Tensor = (gates[:, 1:] - gates[:, :-1]).abs().mean(dim=1)
            if float(g_diff.max().item()) > 1e-6:
                return g_diff
            s_diff: torch.Tensor = (slots[:, 1:] - slots[:, :-1]).norm(dim=-1).mean(dim=1)
            return s_diff
        s_dev: torch.Tensor = (slots[:, 0] - slots[:, 0].mean(dim=1, keepdim=True)).norm(dim=-1)
        out: torch.Tensor = gates[:, 0].abs() + 0.1 * s_dev
        return out

    def forward(
        self, hidden_states: torch.Tensor, causal_temporal: bool = True,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Ground [B, T, D] -> [B, T, N, d_slot] with strictly causal (<= t) or bidirectional pooling."""
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.d_model:
            raise ValueError(f"Expected hidden_states [B, T, {self.d_model}], got {tuple(hidden_states.shape)}")
        in_dtype = hidden_states.dtype
        h = hidden_states.to(dtype=self.key_proj.weight.dtype)
        k, v = self.key_proj(h), self.val_proj(h)  # [B, T, d_slot]
        gates = torch.tanh(self.slot_gate_proj(h))  # [B, T, N]
        logits = torch.matmul(
            self.slot_queries.float().unsqueeze(0), k.float().transpose(-1, -2)
        ) / math.sqrt(float(self.d_slot))
        if causal_temporal:
            # Linear-time strictly causal pooling (<= t): zero future-token leakage, matches T=1 decode.
            w = torch.exp(logits.clamp(-20.0, 20.0))  # [B, N, T]
            if attention_mask is not None:
                w = w * attention_mask.to(device=w.device, dtype=torch.float32).unsqueeze(1)
            denom = torch.cumsum(w, dim=-1).clamp_min(1e-8)
            num = torch.cumsum(w.unsqueeze(-1) * v.to(dtype=torch.float32).unsqueeze(1), dim=2)
            pooled_t = (num / denom.unsqueeze(-1)).transpose(1, 2).to(dtype=v.dtype)  # [B, T, N, d_slot]
        else:
            if attention_mask is not None:
                pad = attention_mask.to(device=logits.device) == 0
                logits = logits.masked_fill(pad.unsqueeze(1), -1e4)
            attn = torch.softmax(logits, dim=-1)
            pooled_t = torch.matmul(attn, v.float()).unsqueeze(1).to(dtype=v.dtype)
        per_step = v.unsqueeze(2) * self.slot_basis.view(1, 1, self.n_slots, self.d_slot)
        gated_q = gates.unsqueeze(-1) * self.slot_queries.view(1, 1, self.n_slots, self.d_slot)
        raw = per_step + gated_q + 0.25 * pooled_t
        return simnorm(self.out_norm(raw), groups=self._groups).to(dtype=in_dtype)
