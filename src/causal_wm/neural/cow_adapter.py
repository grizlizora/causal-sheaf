"""In-Weight 5-10 Shot CoWFastLinear + Exact-SVD/Tikhonov Nullspace + bf16/fp16 & Checkpoints."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from causal_wm.neural.checkpoint import nullspace_basis, tikhonov_projector, to_linalg64
from causal_wm.neural.equilibration import surgical_row_repair
from causal_wm.neural.regime_gate import ImmuneRegimeGate

__all__ = ["CoWFastLinear", "nullspace_basis", "project_nullspace_grad", "tikhonov_projector", "to_linalg64"]


def project_nullspace_grad(
    grad: torch.Tensor, anchor_x: torch.Tensor, ridge: float = 1e-4,
    v_row: torch.Tensor | None = None, p_tikh: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project grad [R, d_in] onto right nullspace, falling back to Tikhonov when full-rank."""
    g64 = to_linalg64(grad)
    if p_tikh is not None: return (g64 @ p_tikh).to(device=grad.device, dtype=grad.dtype)  # noqa: E701
    basis = nullspace_basis(anchor_x, ridge=ridge) if v_row is None else v_row
    if basis is None: return grad  # noqa: E701
    if basis.shape[0] >= grad.shape[-1]:
        return (g64 @ tikhonov_projector(anchor_x)).to(device=grad.device, dtype=grad.dtype)
    return (g64 - (g64 @ basis.T) @ basis).to(device=grad.device, dtype=grad.dtype)


def _roll(lb: float, la: float, drift: float, rb: bool) -> dict[str, float | bool]:
    return {"loss_before": lb, "loss_after": la, "anchor_drift": drift, "rolled_back": rb}


class CoWFastLinear(nn.Module):
    """Frozen immutable base linear + low-rank nullspace-guarded fast delta with Point-A/B CoW."""

    def __init__(self, in_features: int, out_features: int, rank: int = 8, persistence_init: bool = False) -> None:
        super().__init__()
        self.in_features, self.out_features, self.rank = in_features, out_features, min(rank, out_features)
        base_w = torch.empty(out_features, in_features, dtype=torch.float32)
        if persistence_init and in_features >= out_features:
            base_w.normal_(0.0, 0.05)
            base_w[:, :out_features] = torch.eye(out_features, dtype=torch.float32)
        else:
            nn.init.kaiming_uniform_(base_w, a=5.0**0.5)
        self.base_weight = nn.Parameter(base_w, requires_grad=False)
        self.base_bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32), requires_grad=False)
        self.base_sha256: str = self._compute_base_sha256()
        b_init = torch.empty(out_features, self.rank, dtype=torch.float32)
        nn.init.orthogonal_(b_init)
        self.fast_b, self.fast_a = nn.Parameter(b_init), nn.Parameter(torch.zeros(self.rank, in_features))
        self.fast_bias, self.scale = nn.Parameter(torch.zeros(out_features)), nn.Parameter(torch.ones(1))
        self.regime_gate = ImmuneRegimeGate(in_features)

    def _compute_base_sha256(self) -> str:
        h = hashlib.sha256()
        for t in (self.base_weight, self.base_bias):
            h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Any:
        old_dt, res = self.base_weight.dtype, super()._apply(fn, recurse=recurse)  # type: ignore[no-untyped-call]
        if self.base_weight.dtype != old_dt: self.base_sha256 = self._compute_base_sha256()  # noqa: E701
        return res
    def get_extra_state(self) -> dict[str, Any]: return {"base_sha256": self.base_sha256}
    def set_extra_state(self, state: dict[str, Any]) -> None:
        if isinstance(state, dict) and "base_sha256" in state: self.base_sha256 = str(state["base_sha256"])  # noqa: E701
    def verify_base_integrity(self) -> bool: return self._compute_base_sha256() == self.base_sha256

    def forward(self, x: torch.Tensor, gate_x: torch.Tensor | None = None) -> torch.Tensor:
        xm = x if x.dtype == self.base_weight.dtype else x.to(dtype=self.base_weight.dtype)
        fast = self.scale * F.linear(F.linear(xm, self.fast_a), self.fast_b, self.fast_bias)
        base = F.linear(xm, self.base_weight, self.base_bias)
        return (base + self.regime_gate.alpha(xm if gate_x is None else gate_x.to(xm)) * fast).to(dtype=x.dtype)

    def adapt_few_shot(
        self, support_x: torch.Tensor, support_y: torch.Tensor, anchor_x: torch.Tensor | None = None,
        steps: int = 30, anchor_tol: float = 1e-4,
    ) -> dict[str, float | bool]:
        """5-10 shot nullspace/Tikhonov-projected adaptation (FP32 internal math + 1 SVD)."""
        dev, mod_dt = self.base_weight.device, self.base_weight.dtype
        sx = support_x.detach().reshape(-1, self.in_features).to(device=dev, dtype=torch.float32)
        sy = support_y.detach().reshape(-1, self.out_features).to(device=dev, dtype=torch.float32)
        ax = None if (anchor_x is None or anchor_x.numel() == 0) else anchor_x.detach().reshape(
            -1, self.in_features).to(device=dev, dtype=torch.float32)
        with torch.no_grad():
            bw, bb = self.base_weight.detach().float(), self.base_bias.detach().float()
            fa, fb = self.fast_a.detach().float().clone(), self.fast_b.detach().float()
            fa0, fbias, scale_val = fa.clone(), self.fast_bias.detach().float().clone(), float(self.scale.item())
            def _pred(inp: torch.Tensor) -> torch.Tensor:
                return F.linear(inp, bw, bb) + scale_val * F.linear(F.linear(inp, fa), fb, fbias)
            loss_before = float(F.mse_loss(_pred(sx), sy).item())
            fin_in = bool(torch.isfinite(sx).all() and torch.isfinite(sy).all())
            if not fin_in or (ax is not None and not bool(torch.isfinite(ax).all())):
                return _roll(loss_before, loss_before, 0.0, True)
            anchor_ref = _pred(ax).clone() if ax is not None else None
            sx64, v_row, p_tikh = to_linalg64(sx), (nullspace_basis(ax) if ax is not None else None), None
            if ax is not None and v_row is not None:
                sx_p = sx64 - (sx64 @ v_row.T) @ v_row
                if v_row.shape[0] >= self.in_features or float(sx_p.norm()) < 1e-3 * max(float(sx64.norm()), 1e-8):
                    p_tikh = tikhonov_projector(ax)
            s_max = float(torch.linalg.svdvals(sx64)[0].item()) if sx.numel() else 1.0
            fb_norm = float(torch.linalg.svdvals(to_linalg64(fb))[0].item())
            lip = (scale_val * s_max * fb_norm) ** 2 / float(max(sx.shape[0], 1))
            damp, lr = 0.05 * lip, 0.8 / max(1.05 * lip + 1e-4, 1e-4)
            for _ in range(steps):
                err = (_pred(sx) - sy) * (2.0 / float(max(sx.shape[0], 1)))
                grad_a = scale_val * (fb.T @ err.T) @ sx + damp * fa
                if ax is not None:
                    grad_a = project_nullspace_grad(grad_a, ax, v_row=v_row, p_tikh=p_tikh)
                else:
                    fbias.sub_(lr * scale_val * err.mean(dim=0))
                fa.sub_(lr * grad_a)
            drift = 0.0 if (ax is None or anchor_ref is None) else float((_pred(ax) - anchor_ref).abs().max())
            if ax is not None and anchor_ref is not None and drift > anchor_tol > 0.0 and math.isfinite(drift):
                d_fa = fa - fa0
                row_d = abs(scale_val) * (ax @ d_fa.T).abs().amax(dim=0) * fb.abs().amax(dim=0)
                fa = fa0 + surgical_row_repair(d_fa, row_d, anchor_tol)
                drift = float((_pred(ax) - anchor_ref).abs().max())
                if drift > anchor_tol:
                    fa = fa0 + (0.9 * anchor_tol / drift) * (fa - fa0)
                    drift = float((_pred(ax) - anchor_ref).abs().max())
            loss_after = float(F.mse_loss(_pred(sx), sy).item())
            fin = math.isfinite(loss_after) and math.isfinite(drift) and bool(torch.isfinite(fa).all())
            ok = fin and bool(torch.isfinite(fbias).all()) and loss_after <= loss_before + 1e-9
            if not ok or drift > anchor_tol:
                return _roll(loss_before, loss_before, 0.0, True)
            self.fast_a.copy_(fa.to(dtype=mod_dt)); self.fast_bias.copy_(fbias.to(dtype=mod_dt))  # noqa: E702
        return _roll(loss_before, loss_after, drift, False)
