"""3-arm Before-vs-After evaluator: Base (gate=0) vs Flat MLP vs LIVE CausalSheafLayer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.common.reporting import ArmMetrics, assert_disjoint_ids
from benchmarks.common.splits import BenchmarkSplit
from causal_wm import CausalSheafLayer


def _score_preds(preds: torch.Tensor, targets: torch.Tensor, task_type: str, metric: str) -> float:
    if task_type == "regression":
        return float(-F.mse_loss(preds, targets).item())
    p_bin, t_bin = (preds.squeeze(-1) >= 0.0).long(), (targets.squeeze(-1) >= 0.5).long()
    if metric == "f1":
        tp = int(((p_bin == 1) & (t_bin == 1)).sum().item())
        fp = int(((p_bin == 1) & (t_bin == 0)).sum().item())
        fn = int(((p_bin == 0) & (t_bin == 1)).sum().item())
        return (2.0 * tp) / float(max(2 * tp + fp + fn, 1))
    return float((p_bin == t_bin).float().mean().item())


def _fit_frozen_base(tx: torch.Tensor, ty: torch.Tensor, task_type: str, seed: int) -> nn.Linear:
    torch.manual_seed(seed)
    head = nn.Linear(tx.shape[-1], ty.shape[-1], device=tx.device)
    opt = torch.optim.Adam(head.parameters(), lr=0.05)
    for _ in range(60):
        opt.zero_grad()
        pred = head(tx)
        loss = F.binary_cross_entropy_with_logits(pred, ty) if task_type == "binary" else F.mse_loss(pred, ty)
        torch.autograd.backward(loss)
        opt.step()
    for p in head.parameters():
        p.requires_grad = False
    return head


def _calibrate_sheaf_phase1(sheaf: CausalSheafLayer, tx: torch.Tensor, seed: int) -> None:
    """Phase-1 train-only bridge calibration; then freeze everything except transition.fast_*."""
    torch.manual_seed(seed + 17)
    with torch.no_grad():
        sheaf.out_proj.bias.zero_()
        sheaf.gate.fill_(1.0)
    sheaf.out_proj.bias.requires_grad = False
    params = [
        *sheaf.grounder.parameters(), *sheaf.ungrounder.parameters(),
        sheaf.out_proj.weight, sheaf.gate, *sheaf.biv_q.parameters(), *sheaf.biv_k.parameters(),
    ]
    opt, tx3 = torch.optim.Adam(params, lr=3e-2), tx.unsqueeze(1)
    for _ in range(60):
        perm = torch.randperm(tx3.shape[0], device=tx3.device)
        base_h, dh = tx3, tx3[perm] - tx3
        s0, s1 = sheaf.grounder(base_h), sheaf.grounder(base_h + dh)
        tok_s = sheaf.grounder.causal_token_saliency(base_h)
        w = (tok_s / tok_s.sum(dim=-1, keepdim=True).clamp_min(1e-6)).unsqueeze(-1)
        pred_dh = sheaf.gate * sheaf.out_proj(((s1 - s0) * w).sum(dim=2))
        loss = (
            F.mse_loss(pred_dh, dh) + 0.15 * sheaf(tx3, compute_losses=True).cycle_loss
            + 0.05 * (sheaf.gate.abs() - 1.0).pow(2)
        )
        opt.zero_grad()
        torch.autograd.backward(loss)
        opt.step()
    for p in sheaf.parameters():
        p.requires_grad = False
    for p in (sheaf.transition.fast_a, sheaf.transition.fast_b, sheaf.transition.fast_bias):
        p.requires_grad = True
    sheaf.eval()


def evaluate_three_arms(
    split: BenchmarkSplit, seed: int, shots: int = 8, device: str = "cpu", metric_name: str = "accuracy"
) -> dict[str, ArmMetrics]:
    """Run strict 3-arm Before-vs-After benchmark with live CausalSheafLayer.adapt_few_shot."""
    assert_disjoint_ids(split.train_ids, split.test_ids)
    dev = torch.device(device)
    tx, ty = split.train_x.to(dev), split.train_y.to(dev)
    sx, sy = split.support_x[:shots].to(dev), split.support_y[:shots].to(dev)
    ex, ey = split.test_x.to(dev), split.test_y.to(dev)
    ox, oy = split.ood_x.to(dev), split.ood_y.to(dev)
    ax, d_in, d_out = split.anchor_x.to(dev), tx.shape[-1], ty.shape[-1]
    d_slot = min(64, max(32, ax.shape[0] * 2 + 16))
    target_logits = (2.0 * sy - 1.0) * 4.0 if split.task_type == "binary" else sy

    base_head = _fit_frozen_base(tx, ty, split.task_type, seed).to(dev)
    sheaf = CausalSheafLayer(
        d_in, n_slots=2, d_slot=d_slot, action_dim=0, fast_rank=min(16, d_slot), k_min=2, k_max=2
    ).to(dev).eval()
    with torch.no_grad():
        h_a_te = sheaf(ex.unsqueeze(1), compute_losses=False).hidden_states[:, 0]
        h_a_ood = sheaf(ox.unsqueeze(1), compute_losses=False).hidden_states[:, 0]
        anc_ref = base_head(ax).clone()
        arm_a = ArmMetrics(
            "base", metric_name, _score_preds(base_head(h_a_te), ey, split.task_type, metric_name),
            _score_preds(base_head(h_a_ood), oy, split.task_type, metric_name),
            0.0, 0, sheaf.transition.verify_base_integrity(),
        )
    torch.manual_seed(seed + 1)
    mlp = nn.Sequential(nn.Linear(d_in, 24), nn.ReLU(), nn.Linear(24, d_out)).to(dev)
    opt_b = torch.optim.Adam(mlp.parameters(), lr=0.04)
    for x_b, y_b, n_st in ((ax, anc_ref, 50), (sx, target_logits, 40)):
        for _ in range(n_st):
            opt_b.zero_grad()
            torch.autograd.backward(F.mse_loss(base_head(x_b) + mlp(x_b), y_b))
            opt_b.step()
        if n_st == 50:
            with torch.no_grad():
                b_anc_before = (base_head(ax) + mlp(ax)).clone()
    with torch.no_grad():
        b_drift = float(((base_head(ax) + mlp(ax)) - b_anc_before).abs().max().item())
        arm_b = ArmMetrics(
            "flat_mlp", metric_name, _score_preds(base_head(ex) + mlp(ex), ey, split.task_type, metric_name),
            _score_preds(base_head(ox) + mlp(ox), oy, split.task_type, metric_name), b_drift, 0, True,
        )
    _calibrate_sheaf_phase1(sheaf, tx, seed)
    assert abs(float(sheaf.gate.item())) > 1e-2
    with torch.no_grad():
        anc_before = sheaf(ax.unsqueeze(1), compute_losses=False).hidden_states[:, 0].clone()
        pinv_w = torch.linalg.pinv(base_head.weight.detach().float().cpu()).to(dev)
        sup_target_h = sx + (target_logits - base_head(sx)) @ pinv_w.T
    st = sheaf.adapt_few_shot(sx, None, sup_target_h, anchor_h=ax, steps=120, anchor_tol=1e-4)
    with torch.no_grad():
        h_c_te = sheaf(ex.unsqueeze(1), compute_losses=False).hidden_states[:, 0]
        h_c_ood = sheaf(ox.unsqueeze(1), compute_losses=False).hidden_states[:, 0]
        h_c_anc = sheaf(ax.unsqueeze(1), compute_losses=False).hidden_states[:, 0]
        real_drift = float((h_c_anc - anc_before).abs().max().item())
        arm_c = ArmMetrics(
            "causal_sheaf", metric_name, _score_preds(base_head(h_c_te), ey, split.task_type, metric_name),
            _score_preds(base_head(h_c_ood), oy, split.task_type, metric_name),
            real_drift, int(bool(st["rolled_back"])), sheaf.transition.verify_base_integrity(),
        )
    return {"base": arm_a, "flat_mlp": arm_b, "causal_sheaf": arm_c}
