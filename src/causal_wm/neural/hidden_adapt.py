"""Direct 3D residual-stream adaptation (`mode='hidden'`) with C^1 ImmuneRegimeGate + P_perp fallback."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

import causal_wm.neural.bivector_transport as bt
import causal_wm.neural.cycle_bridge as cb
from causal_wm.neural.checkpoint import nullspace_basis


def _project_rows(mat: torch.Tensor, v_row: torch.Tensor | None) -> torch.Tensor:
    if v_row is None:
        return mat
    proj = (mat.to(dtype=torch.float32) @ v_row.T) @ v_row
    return (mat.to(dtype=torch.float32) - proj).to(dtype=mat.dtype)


def _rollback_result(
    layer: Any, snaps: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    gate_snap: dict[str, torch.Tensor], loss_before: float,
) -> dict[str, float | int | bool]:
    tr = layer.transition
    tr.fast_a.copy_(snaps[0])
    tr.fast_b.copy_(snaps[1])
    tr.fast_bias.copy_(snaps[2])
    tr.regime_gate.restore(gate_snap)
    return {
        "loss_before": loss_before, "loss_after": loss_before, "anchor_drift": 0.0,
        "rolled_back": True, "base_sha256_ok": bool(tr.verify_base_integrity()),
        "spawned_confounders": 0, "gate_active": bool(tr.regime_gate.active.item()),
    }


def run_hidden_few_shot(
    layer: Any, s_h: torch.Tensor, support_a: torch.Tensor | None, n_h: torch.Tensor,
    a3: torch.Tensor | None, anchor_a: torch.Tensor | None, steps: int, anchor_tol: float,
) -> dict[str, float | int | bool]:
    """Adapt CoW fast weights on 3D hidden MSE via CoWFastLinear.regime_gate (OOD) or P_perp."""
    tr = layer.transition
    fa, fb, fbias = tr.fast_a, tr.fast_b, tr.fast_bias
    snaps = (fa.detach().clone(), fb.detach().clone(), fbias.detach().clone())
    orig_req = (fa.requires_grad, fb.requires_grad, fbias.requires_grad)
    gate_snap = tr.regime_gate.snapshot()
    d_in = int(fa.shape[-1])

    with torch.no_grad():
        pred0 = layer(s_h, action_emb=support_a, compute_losses=False).hidden_states[:, -1].float()
        loss_before = float(F.mse_loss(pred0, n_h[:, -1].float()).item())
        anc_before: torch.Tensor | None = None
        v_row: torch.Tensor | None = None
        gate_active = False
        if a3 is None:
            tr.regime_gate.active.fill_(False)
        else:
            anc_out = layer(a3, action_emb=anchor_a, compute_losses=False).hidden_states
            anc_before = anc_out.detach().clone()
            a_v = bt.gate_features(layer, a3, anchor_a).reshape(-1, d_in)
            s_v = bt.gate_features(layer, s_h, support_a).reshape(-1, d_in)
            gate_active = tr.regime_gate.fit_self_boundary(a_v, s_v)
            if not gate_active:
                a_tx = cb.concat_action_to_slots(layer.grounder(a3), anchor_a, layer.action_dim).reshape(-1, d_in)
                v64 = nullspace_basis(a_tx, ridge=1e-4)
                if v64 is not None:
                    max_keep = max(1, d_in - max(8, d_in // 4))
                    v_row = v64[: min(v64.shape[0], max_keep)].to(device=fa.device, dtype=torch.float32)

    target_last = n_h[:, -1].detach().float()
    live_ps = [fa, fb, fbias] if gate_active else [fa]
    low_prec = fa.dtype in (torch.bfloat16, torch.float16)
    lr = 5e-2 if gate_active else 0.25
    with torch.enable_grad():
        for p in live_ps:
            p.requires_grad_(True)
        opt_ps = [p.detach().float().clone().requires_grad_(True) for p in live_ps] if low_prec else live_ps
        opt = torch.optim.Adam(opt_ps, lr=lr)
        for _ in range(max(steps, 1)):
            if low_prec:
                with torch.no_grad():
                    for p, m in zip(live_ps, opt_ps, strict=True):
                        p.copy_(m.to(dtype=p.dtype))
            for p in live_ps:
                p.grad = None
            opt.zero_grad()
            pred = layer(s_h, action_emb=support_a, compute_losses=False).hidden_states[:, -1].float()
            reg = fa.float().pow(2).mean() + (fb.float().pow(2).mean() if gate_active else 0.0)
            torch.autograd.backward(F.mse_loss(pred, target_last) + 1e-4 * reg)
            if low_prec:
                for p, m in zip(live_ps, opt_ps, strict=True):
                    m.grad = None if p.grad is None else p.grad.detach().float()
            opt.step()
            with torch.no_grad():
                if not gate_active:
                    ref0 = snaps[0].float() if low_prec else snaps[0]
                    opt_ps[0].copy_(ref0 + _project_rows(opt_ps[0].detach() - ref0, v_row))
                if low_prec:
                    for p, m in zip(live_ps, opt_ps, strict=True):
                        p.copy_(m.to(dtype=p.dtype))

    for p, req in zip((fa, fb, fbias), orig_req, strict=True):
        p.requires_grad_(req)

    with torch.no_grad():
        drift = 0.0
        if a3 is not None and anc_before is not None:
            anc_after = layer(a3, action_emb=anchor_a, compute_losses=False).hidden_states
            drift = float((anc_after - anc_before).abs().max().item())
            if not gate_active and drift > anchor_tol and math.isfinite(drift) and drift > 0.0:
                alpha = 0.9 * anchor_tol / drift
                fa.copy_(snaps[0] + alpha * (fa.detach() - snaps[0]))
                anc_after = layer(a3, action_emb=anchor_a, compute_losses=False).hidden_states
                drift = float((anc_after - anc_before).abs().max().item())
        pred_f = layer(s_h, action_emb=support_a, compute_losses=False).hidden_states[:, -1].float()
        loss_after = float(F.mse_loss(pred_f, target_last).item())
        bad = (
            not math.isfinite(loss_after) or not math.isfinite(drift) or not torch.isfinite(fa).all()
            or not torch.isfinite(fb).all() or not torch.isfinite(fbias).all()
            or loss_after > loss_before + 1e-9 or drift > anchor_tol
        )
        if bad:
            return _rollback_result(layer, snaps, gate_snap, loss_before)
    return {
        "loss_before": loss_before, "loss_after": loss_after, "anchor_drift": drift,
        "rolled_back": False, "base_sha256_ok": bool(tr.verify_base_integrity()),
        "spawned_confounders": 0, "gate_active": gate_active,
    }
