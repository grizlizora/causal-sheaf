"""Honest neural verification suite for CausalSheafLayer, CoW+Nullspace, 128-slot routing & confounder synth."""

from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from causal_wm import CausalSheafLayer
from causal_wm.neural import CoWFastLinear, LatentConfounderSynthesizer, anti_collapse_loss, effective_rank


def test_plugin_identity_grad_flow_do_surgery_and_determinism() -> None:
    """Identity at init (gate=0), clean grad flow, differentiable do_mask surgery & determinism."""
    torch.manual_seed(42)
    layer = CausalSheafLayer(d_model=24, n_slots=8, d_slot=8, action_dim=4, k_min=2, k_max=6)
    h, a = torch.randn(2, 3, 24, requires_grad=True), torch.randn(2, 3, 4, requires_grad=True)
    out = layer(h, action_emb=a)
    assert torch.allclose(out.hidden_states, h, atol=1e-6)
    assert torch.allclose(out.causal_bivector, -out.causal_bivector.transpose(-1, -2), atol=1e-6)
    assert all(torch.isfinite(x).all() for x in (out.hidden_states, out.fail_potential, out.epistemic_var))
    do_mask = torch.zeros(2, out.active_slot_idx.shape[-1])
    do_mask[:, 0] = 1.0
    out_do = layer(h, action_emb=a, do_mask=do_mask)
    assert torch.allclose(out_do.epistemic_var[:, 0], torch.zeros(2), atol=1e-6)
    assert torch.allclose(out_do.causal_bivector, -out_do.causal_bivector.transpose(-1, -2), atol=1e-6)
    assert not torch.allclose(out_do.causal_bivector, out.causal_bivector, atol=1e-5)
    loss = out.hidden_states.sum() + out.fail_potential.sum() + out.epistemic_var.sum() + out.anti_collapse_loss
    loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all() and float(h.grad.abs().sum().item()) > 0.0
    assert a.grad is not None and torch.isfinite(a.grad).all() and float(a.grad.abs().sum().item()) > 0.0
    assert layer.gate.grad is not None and torch.isfinite(layer.gate.grad).all()
    with torch.no_grad():
        o1, o2 = layer(h.detach(), action_emb=a.detach()), layer(h.detach(), action_emb=a.detach())
    assert torch.equal(o1.hidden_states, o2.hidden_states) and torch.equal(o1.causal_bivector, o2.causal_bivector)


def test_few_shot_cow_nullspace_vs_mlp_forgetting_and_rollback() -> None:
    """8-shot CoW+Nullspace beats flat MLP without anchor forgetting, keeps base SHA-256 & rolls back."""
    torch.manual_seed(7)
    d_in, d_out = 16, 8
    w_nov = torch.randn(d_out, d_in) * 0.6
    x_anc, x_nov_tr, x_nov_te = torch.zeros(12, d_in), torch.zeros(8, d_in), torch.zeros(32, d_in)
    x_anc[:, :6], x_nov_tr[:, 6:], x_nov_te[:, 6:] = torch.randn(12, 6), torch.randn(8, 10), torch.randn(32, 10)
    y_nov_tr, y_nov_te = x_nov_tr @ w_nov.T + 0.03 * torch.randn(8, d_out), x_nov_te @ w_nov.T

    cow = CoWFastLinear(d_in, d_out, rank=8)
    with torch.no_grad():
        anc_ref, mse_before = cow(x_anc).clone(), float(F.mse_loss(cow(x_nov_te), y_nov_te).item())
    stats = cow.adapt_few_shot(x_nov_tr, y_nov_tr, anchor_x=x_anc, steps=40)
    with torch.no_grad():
        mse_cow = float(F.mse_loss(cow(x_nov_te), y_nov_te).item())
        cow_anc_drift = float((cow(x_anc) - anc_ref).abs().max().item())
    assert not stats["rolled_back"] and cow.verify_base_integrity()
    assert mse_cow < 0.25 * mse_before and cow_anc_drift < 1e-4
    mlp = nn.Sequential(nn.Linear(d_in, 24), nn.ReLU(), nn.Linear(24, d_out))
    for x_b, y_b, n_st in ((x_anc, anc_ref, 80), (x_nov_tr, y_nov_tr, 40)):
        opt = torch.optim.Adam(mlp.parameters(), lr=0.05)
        for _ in range(n_st):
            opt.zero_grad()
            torch.autograd.backward(F.mse_loss(mlp(x_b), y_b))
            opt.step()
        if n_st == 80:
            with torch.no_grad():
                mlp_anc_before: torch.Tensor = mlp(x_anc).clone()
    with torch.no_grad():
        mlp_anc_drift = float((mlp(x_anc) - mlp_anc_before).abs().max().item())
        mse_mlp = float(F.mse_loss(mlp(x_nov_te), y_nov_te).item())
    assert mlp_anc_drift > 0.05 and cow_anc_drift < 1e-2 * mlp_anc_drift and mse_cow < mse_mlp

    snap = cow.fast_a.detach().clone()
    assert cow.adapt_few_shot(x_nov_tr, y_nov_tr, anchor_x=x_anc, anchor_tol=-1.0)["rolled_back"] is True
    assert torch.equal(cow.fast_a, snap)
    layer = CausalSheafLayer(16, n_slots=4, d_slot=16, action_dim=4, fast_rank=8, k_min=2, k_max=2)
    h_anc, a_anc = torch.zeros(3, 16), torch.zeros(3, 4)
    h_anc[:, :4] = torch.randn(3, 4)
    h_sup, a_sup = torch.randn(8, 16), torch.randn(8, 4)
    l_st = layer.adapt_few_shot(
        h_sup, a_sup, h_sup + 0.5 * torch.cat((a_sup, torch.zeros(8, 12)), dim=-1), anchor_h=h_anc, anchor_a=a_anc
    )
    assert not l_st["rolled_back"] and float(l_st["loss_after"]) < float(l_st["loss_before"])
    assert float(l_st["anchor_drift"]) < 1e-4 and layer.transition.verify_base_integrity()


def test_adaptive_sparse_routing_128_slots_and_speed() -> None:
    """N=128 slots: k_active adapts to active concepts (4 vs 12) and runs < 25 ms on CPU."""
    torch.manual_seed(11)
    layer = CausalSheafLayer(d_model=128, n_slots=128, d_slot=8, k_min=2, k_max=24)
    base = torch.randn(2, 1, 128).expand(2, 4, 128).clone()
    h4, h12 = base.clone(), base.clone()
    h4[:, :, :4] += torch.randn(2, 4, 4) * 3.0
    h12[:, :, :12] += torch.randn(2, 4, 12) * 3.0
    with torch.no_grad():
        _ = layer(h4)
        t0 = time.perf_counter()
        out4 = layer(h4)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out12 = layer(h12)
    k4, k12 = out4.active_slot_idx.shape[-1], out12.active_slot_idx.shape[-1]
    assert 2 <= k4 < k12 <= 24 and k12 < 32 and elapsed_ms < 25.0


def test_latent_confounder_synthesis_ablation_and_no_false_positives() -> None:
    """Common cause U triggers synthesis & slashes MSE vs synth_enabled=False; 0 FP on i.i.d. noise."""
    torch.manual_seed(99)
    layer_on = CausalSheafLayer(16, n_slots=2, d_slot=8, action_dim=2, k_min=2, k_max=2, synth_enabled=True)
    layer_off = CausalSheafLayer(16, n_slots=2, d_slot=8, action_dim=2, k_min=2, k_max=2, synth_enabled=False)
    layer_off.load_state_dict(layer_on.state_dict())

    u_dir = torch.randn(1, 16)
    h_tr, a_tr = torch.randn(10, 16) * 0.2, torch.randn(10, 2) * 0.2
    h_nxt_tr = h_tr + (torch.randn(10, 1) * 2.5) @ u_dir + 0.02 * torch.randn(10, 16)
    st_on = layer_on.adapt_few_shot(h_tr, a_tr, h_nxt_tr, steps=20)
    st_off = layer_off.adapt_few_shot(h_tr, a_tr, h_nxt_tr, steps=20)
    assert int(st_on["spawned_confounders"]) >= 1 and int(st_off["spawned_confounders"]) == 0

    h_te, a_te = torch.randn(32, 16) * 0.2, torch.randn(32, 2) * 0.2
    h_nxt_te = h_te + (torch.randn(32, 1) * 2.5) @ u_dir + 0.02 * torch.randn(32, 16)
    with torch.no_grad():
        out_on, out_off = layer_on(h_te.unsqueeze(1), a_te), layer_off(h_te.unsqueeze(1), a_te)
        assert out_on.causal_bivector.shape[-1] == 2 + int(st_on["spawned_confounders"])
        assert float(out_on.epistemic_var.mean().item()) < float(out_off.epistemic_var.mean().item())
        assert layer_on._last_adapt_idx is not None
        true_slots = layer_on.grounder(h_nxt_te.unsqueeze(1))[:, :, layer_on._last_adapt_idx, :]
        pred_off = layer_off.predict_next_slots(h_te, a_te)
        obs_res = torch.zeros_like(pred_off)
        obs_res[..., 0, :] = true_slots[..., 0, :] - pred_off[..., 0, :]
        pred_on = layer_on.predict_next_slots(h_te, a_te, observed_residual=obs_res, observed_slot=0)
        assert float(F.mse_loss(pred_on[..., 1, :], true_slots[..., 1, :]).item()) < 0.4 * float(
            F.mse_loss(pred_off[..., 1, :], true_slots[..., 1, :]).item()
        )
    for seed in range(5):
        g = torch.Generator().manual_seed(500 + seed)
        assert LatentConfounderSynthesizer().inspect_and_synthesize(torch.randn(10, 4, 8, generator=g))[0] == 0


def test_anti_collapse_oracle() -> None:
    """anti_collapse_loss spikes strictly on rank-1/constant collapsed slots vs isotropic slots."""
    torch.manual_seed(123)
    iso = torch.randn(16, 4, 8)
    rank1 = torch.randn(16, 4, 1) * torch.randn(1, 1, 8) + 1e-4 * torch.randn(16, 4, 8)
    const = torch.ones(16, 4, 8) * 0.5
    assert float(effective_rank(iso).item()) > 5.0 and float(effective_rank(rank1).item()) < 1.5
    assert float(effective_rank(const).item()) < 1.2
    assert min(float(anti_collapse_loss(rank1).item()), float(anti_collapse_loss(const).item())) > 3.0 * float(
        anti_collapse_loss(iso).item()
    )
