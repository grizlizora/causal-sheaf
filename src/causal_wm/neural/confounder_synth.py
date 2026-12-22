"""Dynamic Latent Confounder Discovery & Node Synthesis via Residual SVD + NIS Joseph Variance."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from causal_wm.neural.cow_adapter import to_linalg64
from causal_wm.neural.cycle_bridge import align_slot_ids, map_slot_weights


class LatentConfounderSynthesizer(nn.Module):
    """Detects unobserved common cause U across >= 2 slots and synthesizes latent node u_lat."""

    def __init__(self, max_confounders: int = 4) -> None:
        super().__init__()
        self.max_confounders = max_confounders
        self._loadings: list[torch.Tensor] = []
        self._slot_weights: list[torch.Tensor] = []
        self._active_slot_ids: list[torch.Tensor] = []

    @property
    def spawned_count(self) -> int: return len(self._loadings)

    def reset(self) -> None:
        self._loadings.clear(); self._slot_weights.clear(); self._active_slot_ids.clear()  # noqa: E702

    def get_extra_state(self) -> dict[str, list[torch.Tensor]]:
        pairs = (("l", self._loadings), ("w", self._slot_weights), ("i", self._active_slot_ids))
        return {k: [t.detach().cpu() for t in v] for k, v in pairs}

    def set_extra_state(self, state: dict[str, list[torch.Tensor]]) -> None:
        if isinstance(state, dict):
            self._loadings, self._slot_weights, self._active_slot_ids = (
                [t.detach().clone() for t in state.get(k, [])] for k in ("l", "w", "i")
            )

    def inspect_and_synthesize(
        self, residuals: torch.Tensor, slot_ids: torch.Tensor | None = None
    ) -> tuple[int, torch.Tensor | None]:
        """Inspect K x k_active x d_slot residuals; synthesize u_lat only on true common cause."""
        if residuals.ndim != 3:
            raise ValueError(f"Expected residuals [K, k_active, d_slot], got {tuple(residuals.shape)}")
        k_shots, n_active, d_slot = residuals.shape
        r_f = residuals.detach().to(dtype=torch.float32)
        if k_shots < 4 or n_active < 2 or not bool(torch.isfinite(r_f).all()) or float((r_f ** 2).mean()) < 1e-6:
            return 0, None
        r_mat = r_f.reshape(k_shots, n_active * d_slot)
        try:
            _, svals, vh = torch.linalg.svd(to_linalg64(r_mat - r_mat.mean(0, keepdim=True)), full_matrices=False)
        except RuntimeError:
            return 0, None
        valid_e = (svals ** 2)[: min(int(svals.numel()), k_shots - 1)]
        total_e = float(valid_e.sum().item())
        if total_e < 1e-8 or valid_e.numel() < 2:
            return 0, None
        e0, tail = float(valid_e[0].item()), valid_e[1:]
        t_med = float(torch.median(tail).item())
        t_mad = float(torch.median((tail - t_med).abs()).item()) + 0.12 * float(valid_e.mean().item()) + 1e-6
        evr_min = max(0.55, 1.0 / float(valid_e.numel()) + 0.48)
        if e0 / total_e < evr_min or e0 / max(t_med, 1e-8) < 5.0 or (e0 - t_med) / t_mad < 4.5:
            return 0, None
        v0 = vh[0].to(device=r_f.device, dtype=torch.float32).reshape(n_active, d_slot)
        slot_norms = v0.norm(dim=-1)
        if int((slot_norms >= 0.25 * float(slot_norms.max().item())).sum().item()) < 2:
            return 0, None
        loading = v0 * (float(svals[0].item()) / math.sqrt(float(k_shots)))
        if len(self._loadings) < self.max_confounders:
            ids = torch.arange(n_active, device=r_f.device, dtype=torch.long) if slot_ids is None else slot_ids
            w_n = slot_norms / slot_norms.norm().clamp_min(1e-6)
            self._loadings.append(loading); self._slot_weights.append(w_n)  # noqa: E702
            self._active_slot_ids.append(ids.detach().to(device=r_f.device, dtype=torch.long))
        return self.spawned_count, loading

    def augment_bivector(
        self, base_bivector: torch.Tensor, active_idx: torch.Tensor | None = None,
        do_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attach directed u_lat -> observed slots (by global slot ID), severed by do_mask."""
        if not self._slot_weights: return base_bivector  # noqa: E701
        b_size, k_act, _ = base_bivector.shape
        dev, dt, k_eff = base_bivector.device, base_bivector.dtype, k_act + len(self._slot_weights)
        out = base_bivector.new_zeros((b_size, k_eff, k_eff))
        out[:, :k_act, :k_act] = base_bivector
        keep = (1.0 - do_mask.to(device=dev, dtype=dt)) if do_mask is not None else None
        for idx, (sw, sids) in enumerate(zip(self._slot_weights, self._active_slot_ids, strict=True)):
            vals = map_slot_weights(sw, sids, active_idx, k_act, b_size, dev, dt)
            vals = vals * keep if keep is not None else vals
            out[:, k_act + idx, :k_act] += vals; out[:, :k_act, k_act + idx] -= vals  # noqa: E702
        return out

    def joseph_variance_update(
        self, prior_var: torch.Tensor, obs_noise_var: float = 0.05, active_idx: torch.Tensor | None = None,
        innovation_sq: torch.Tensor | None = None, adapt_rate: float = 0.12,
    ) -> torch.Tensor:
        """Exact scalar Joseph-form update with optional NIS-adaptive R_eff inflation."""
        if not self._slot_weights:
            return prior_var
        p, r_obs = prior_var.to(dtype=torch.float32).clamp_min(1e-6), max(obs_noise_var, 1e-6)
        inn = None if innovation_sq is None else innovation_sq.to(p).clamp_min(0.0)
        for sw, sids in zip(self._slot_weights, self._active_slot_ids, strict=True):
            h = map_slot_weights(sw, sids, active_idx, p.shape[-1], p.shape[0], p.device, torch.float32)
            r_eff: float | torch.Tensor = r_obs
            if inn is not None:
                nis = inn / (p * (h ** 2) + r_obs).clamp_min(1e-6)
                r_eff = r_obs * (1.0 + adapt_rate * (nis - 1.0).clamp_min(0.0)).clamp(1.0, 12.0)
            k_gain = (p * h) / (p * (h ** 2) + r_eff)
            p = ((1.0 - k_gain * h) ** 2) * p + (k_gain ** 2) * r_eff
        return p.to(dtype=prior_var.dtype)

    def predict_correction(
        self, partial_residuals: torch.Tensor, observed_slot: int = 0, active_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Infer u_hat from observed_slot residual; handles heterogeneous 2D [B, k_act] per batch row."""
        if not self._loadings:
            return torch.zeros_like(partial_residuals)
        is_3d = partial_residuals.ndim == 3
        r4 = partial_residuals.unsqueeze(1) if is_3d else partial_residuals
        dev, dt, b_size, corr = r4.device, r4.dtype, r4.shape[0], torch.zeros_like(r4)
        for loading, sids in zip(self._loadings, self._active_slot_ids, strict=True):
            l_dev = loading.to(device=dev, dtype=dt)
            if active_idx is not None:
                al = align_slot_ids(sids, active_idx, b_size, dev, torch.float32)
                l_b = torch.matmul(al, l_dev.float()).to(dtype=dt)
            elif l_dev.shape[0] == r4.shape[-2]:
                l_b = l_dev.unsqueeze(0).expand(b_size, -1, -1)
            else:
                continue
            l_obs = l_b[:, observed_slot, :]
            denom, dot = (l_obs * l_obs).sum(dim=-1), (r4[:, :, observed_slot, :] * l_obs.unsqueeze(1)).sum(dim=-1)
            u_hat = (denom >= 1e-12).to(dtype=dt).unsqueeze(1) * dot / (denom.unsqueeze(1) + 1e-6)
            corr = corr + u_hat.unsqueeze(-1).unsqueeze(-1) * l_b.unsqueeze(1)
        return corr.squeeze(1) if is_3d else corr
