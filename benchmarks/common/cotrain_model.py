"""Phase-1 co-training and Phase-2 K-shot adaptation helpers for parameter-matched Transformers."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.common import cotrain_arch as ca
from benchmarks.common.cotrain_data import CoTrainDataset
from causal_wm import AttachedSheafHandle


def phase1_cotrain(
    van_m: ca.CausalSeqTransformer, sheaf_m: ca.CausalSeqTransformer, handle: AttachedSheafHandle,
    data: CoTrainDataset, steps: int, batch_size: int, seed: int, device: torch.device,
) -> None:
    """Identical Phase-1 AdamW training schedule & batch order for Vanilla and CausalSheaf arms."""
    tx, ty = data.train_x.to(device), data.train_y.to(device)
    torch.manual_seed(seed + 101)
    with torch.no_grad():
        handle.sheaf.out_proj.bias.zero_()
    handle.sheaf.out_proj.bias.requires_grad = False
    for p in (handle.sheaf.transition.fast_a, handle.sheaf.transition.fast_b, handle.sheaf.transition.fast_bias):
        p.requires_grad = False
    opt_v = torch.optim.AdamW(van_m.parameters(), lr=3e-3, weight_decay=1e-4)
    sheaf_p = [p for p in (*sheaf_m.parameters(), *handle.sheaf.parameters()) if p.requires_grad]
    opt_s = torch.optim.AdamW(sheaf_p, lr=3e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed + 77)
    cap: list[torch.Tensor | None] = [None]
    cap_h = handle.sheaf.register_forward_pre_hook(lambda _m, inp: cap.__setitem__(0, inp[0].detach()))
    for m in (van_m, sheaf_m, handle.sheaf):
        m.train()
    for _ in range(steps):
        idx = torch.randint(0, tx.shape[0], (min(batch_size, tx.shape[0]),), generator=g)
        xb, yb = tx[idx], ty[idx]
        opt_v.zero_grad()
        torch.autograd.backward(F.binary_cross_entropy_with_logits(van_m(xb), yb))
        opt_v.step()
        opt_s.zero_grad()
        logits_s = sheaf_m(xb)
        out, h_mid = handle.last_output, cap[0]
        assert out is not None and h_mid is not None
        h_last = h_mid[:, -1:]
        dh = h_last[torch.randperm(h_last.shape[0], generator=g).to(device)] - h_last
        s0, s1 = handle.sheaf.grounder(h_last), handle.sheaf.grounder(h_last + dh)
        ts = handle.sheaf.grounder.causal_token_saliency(h_last)
        w_t = (ts / ts.sum(dim=-1, keepdim=True).clamp_min(1e-6)).unsqueeze(-1)
        d_loss = F.mse_loss(handle.sheaf.gate * handle.sheaf.out_proj(((s1 - s0) * w_t).sum(dim=2)), dh)
        loss_s = (
            F.binary_cross_entropy_with_logits(logits_s, yb)
            + 0.1 * out.cycle_loss + 0.05 * out.anti_collapse_loss + 0.25 * d_loss
        )
        torch.autograd.backward(loss_s)
        opt_s.step()
    cap_h.remove()
    for m in (van_m, sheaf_m, handle.sheaf):
        m.eval()


def run_phase2_arms(
    van_m: ca.CausalSeqTransformer, sheaf_m: ca.CausalSeqTransformer, handle: AttachedSheafHandle,
    data: CoTrainDataset, p_van: int, p_sheaf: int, device: torch.device, seed: int,
) -> dict[str, ca.CoTrainArmResult]:
    """Evaluate Arm A (Base), Arm B (Flat Adapter + Anchor Replay), and Arm C (C^1 Immune Gate 3D)."""
    sx, sy = data.support_x.to(device), data.support_y.to(device)
    ex, ey = data.test_x.to(device), data.test_y.to(device)
    ox, oy = data.ood_x.to(device), data.ood_y.to(device)
    ax, ay = data.anchor_x.to(device), data.anchor_y.to(device)
    with torch.no_grad():
        van_anc_ref = van_m(ax).clone()
        arm_a = ca.CoTrainArmResult(
            "vanilla_base", p_van, ca.binary_acc(van_m(ex), ey), ca.binary_acc(van_m(ox), oy),
            ca.binary_acc(van_anc_ref, ay), 0.0, True,
        )
    torch.manual_seed(seed + 9)
    van_b = copy.deepcopy(van_m).eval()
    for p in van_b.parameters():
        p.requires_grad = False
    flat_ad = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 64)).to(device)
    nn.init.zeros_(flat_ad[2].weight)  # type: ignore[arg-type]
    nn.init.zeros_(flat_ad[2].bias)  # type: ignore[arg-type]
    h_hook = van_b.layers[2].register_forward_hook(lambda _m, _i, o: o + flat_ad(o))
    opt_b = torch.optim.Adam(flat_ad.parameters(), lr=2e-2)
    for _ in range(50):
        opt_b.zero_grad()
        loss_b = F.binary_cross_entropy_with_logits(van_b(sx), sy) + 0.5 * F.mse_loss(van_b(ax), van_anc_ref)
        torch.autograd.backward(loss_b)
        opt_b.step()
    with torch.no_grad():
        b_anc = van_b(ax)
        arm_b = ca.CoTrainArmResult(
            "vanilla_flat_adapter", p_van + ca.count_params(flat_ad), ca.binary_acc(van_b(ex), ey),
            ca.binary_acc(van_b(ox), oy), ca.binary_acc(b_anc, ay),
            float((b_anc - van_anc_ref).abs().max().item()), True,
        )
    h_hook.remove()

    # Arm C: Record explicit Pre-Adapt accuracy, then run native 3D mode='hidden' with C^1 Immune Gate.
    torch.manual_seed(seed + 202)
    for p in (*sheaf_m.parameters(), *handle.sheaf.parameters()):
        p.requires_grad = False
    with torch.no_grad():
        pre_te, pre_oo = ca.binary_acc(sheaf_m(ex), ey), ca.binary_acc(sheaf_m(ox), oy)
        sheaf_anc_ref = sheaf_m(ax).clone()
        handle.detach()
        h_sup_in, h_anc_in = sheaf_m.in_proj(sx), sheaf_m.in_proj(ax)
        for blk in sheaf_m.layers[:3]:
            h_sup_in, h_anc_in = blk(h_sup_in), blk(h_anc_in)
        h_sup_post = handle.sheaf(h_sup_in).hidden_states
    delta_sup = torch.zeros_like(h_sup_post[:, -1:]).requires_grad_(True)
    opt_t = torch.optim.Adam([delta_sup], lr=0.15)
    z_pre = torch.zeros_like(h_sup_post[:, :-1])
    for _ in range(35):
        opt_t.zero_grad()
        d_pad = torch.cat((z_pre, delta_sup), dim=1)
        loss_t = F.binary_cross_entropy_with_logits(sheaf_m.forward_from_layer(h_sup_post + d_pad, 3), sy)
        torch.autograd.backward(loss_t + 0.05 * delta_sup.pow(2).mean())
        opt_t.step()
    target_3d = (h_sup_post + torch.cat((z_pre, delta_sup.detach()), dim=1)).detach()
    handle.sheaf.adapt_few_shot(
        h_sup_in.detach(), None, target_3d, anchor_h=h_anc_in.detach(), steps=120, anchor_tol=1e-4, mode="hidden"
    )
    re_hook = sheaf_m.layers[2].register_forward_hook(lambda _m, _i, o: handle.sheaf(o).hidden_states)
    with torch.no_grad():
        c_anc = sheaf_m(ax)
        arm_c = ca.CoTrainArmResult(
            "causal_sheaf_cotrained", p_sheaf, ca.binary_acc(sheaf_m(ex), ey), ca.binary_acc(sheaf_m(ox), oy),
            ca.binary_acc(c_anc, ay), float((c_anc - sheaf_anc_ref).abs().max().item()),
            handle.sheaf.transition.verify_base_integrity(), pre_test_acc=pre_te, pre_ood_acc=pre_oo,
        )
    re_hook.remove()
    return {"vanilla_base": arm_a, "vanilla_flat_adapter": arm_b, "causal_sheaf_cotrained": arm_c}
