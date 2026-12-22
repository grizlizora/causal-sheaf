"""Adaptive Sparse Causal Router (3-10% active memory via cumulative energy knee)."""

from __future__ import annotations

import torch
import torch.nn as nn

from causal_wm.knee_governor import adaptive_knee_horizon


class AdaptiveSparseRouter(nn.Module):
    """Selects k_active slots adaptively via cumulative saliency knee-point (O(N log N))."""

    def __init__(self, k_min: int = 2, k_max: int = 24) -> None:
        super().__init__()
        if k_min < 1 or k_max < k_min:
            raise ValueError(f"Invalid safety rails: k_min={k_min}, k_max={k_max}")
        self.k_min = k_min
        self.k_max = k_max

    def select_k_active(self, mean_saliency: torch.Tensor) -> int:
        """Choose k_active adaptively from descending cumulative energy knee-point."""
        n = int(mean_saliency.numel())
        hi = min(self.k_max, n)
        lo = min(self.k_min, hi)
        if n <= lo:
            return n
        s = mean_saliency.detach().to(dtype=torch.float32).clamp_min(0.0)
        s_sorted, _ = torch.sort(s, descending=True)
        total = float(s_sorted.sum().item())
        if total < 1e-8:
            return lo
        cum = torch.cumsum(s_sorted, dim=0) / total
        k_knee = adaptive_knee_horizon(tuple(float(v) for v in cum.tolist()), hi)
        return max(lo, min(hi, k_knee))

    def forward(
        self, slots: torch.Tensor, saliency: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Route [B, T, N, d] or [B, N, d] -> (active_slots, active_idx [B, k], k_active)."""
        if saliency.ndim != 2:
            raise ValueError(f"Expected saliency [B, N], got {tuple(saliency.shape)}")
        k_active = self.select_k_active(saliency.mean(dim=0))
        active_idx = torch.topk(saliency, k=k_active, dim=-1).indices  # [B, k_active]
        if slots.ndim == 3:
            idx_exp = active_idx.unsqueeze(-1).expand(-1, -1, slots.shape[-1])
            gathered = torch.gather(slots, dim=1, index=idx_exp)
            return gathered, active_idx, k_active
        if slots.ndim == 4:
            b, t, _n, d = slots.shape
            idx_exp = active_idx.view(b, 1, k_active, 1).expand(b, t, k_active, d)
            gathered = torch.gather(slots, dim=2, index=idx_exp)
            return gathered, active_idx, k_active
        raise ValueError(f"Expected 3D or 4D slots tensor, got {tuple(slots.shape)}")
