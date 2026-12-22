"""Hardening tests: do_mask vs confounders, global active_idx alignment, Joseph form, K=5 FP & MPS."""

from __future__ import annotations

import torch

from causal_wm import CausalSheafLayer
from causal_wm.neural import LatentConfounderSynthesizer, effective_rank, simnorm


def test_do_mask_after_confounder_synthesis_and_k_eq_n_permutation() -> None:
    """Pearl do_mask severs u_lat -> do(k), zeroes epistemic_var & permutes k_act == n_slots masks."""
    torch.manual_seed(99)
    layer = CausalSheafLayer(16, n_slots=2, d_slot=8, action_dim=2, k_min=2, k_max=2, synth_enabled=True)
    u_dir = torch.randn(1, 16)
    h_tr, a_tr = torch.randn(10, 16) * 0.2, torch.randn(10, 2) * 0.2
    h_nxt = h_tr + (torch.randn(10, 1) * 2.5) @ u_dir + 0.02 * torch.randn(10, 16)
    st = layer.adapt_few_shot(h_tr, a_tr, h_nxt, steps=20)
    assert int(st["spawned_confounders"]) >= 1

    # Force topk to permute slot order to [1, 0] even though k_act == n_slots == 2.
    h_q, a_q = torch.randn(2, 3, 16), torch.randn(2, 3, 2)
    sal = torch.tensor([[0.1, 5.0], [0.1, 5.0]])
    do_global = torch.tensor([[1.0, 0.0], [1.0, 0.0]])  # Intervene on global slot 0 (at active pos 1).
    with torch.no_grad():
        out = layer(h_q, action_emb=a_q, do_mask=do_global, slot_saliency=sal)
    assert out.active_slot_idx[0].tolist() == [1, 0]
    # Active pos 1 (global slot 0) has exact 0.0 incoming u_lat edge and exact 0.0 epistemic_var.
    assert float(out.causal_bivector[0, 2, 1].item()) == 0.0
    assert float(out.causal_bivector[0, 1, 2].item()) == 0.0
    assert float(out.epistemic_var[0, 1].item()) == 0.0
    # Unintervened active pos 0 (global slot 1) keeps non-zero u_lat edge and positive variance.
    assert abs(float(out.causal_bivector[0, 2, 0].item())) > 1e-4
    assert float(out.epistemic_var[0, 0].item()) > 0.0


def test_confounder_global_slot_alignment_and_exact_joseph_form() -> None:
    """Global slot ID alignment handles mismatched/swapped active_idx & exact Joseph form for sw != 1."""
    torch.manual_seed(7)
    synth = LatentConfounderSynthesizer()
    u = torch.randn(8, 1, 1) * 2.5
    c = torch.tensor([[[1.2, 0.6, -0.4, 0.2], [0.3, -0.5, 0.4, 0.1]]])
    residuals = u * c + 0.02 * torch.randn(8, 2, 4)
    spawned, _ = synth.inspect_and_synthesize(residuals, slot_ids=torch.tensor([0, 1]))
    assert spawned == 1
    sw = synth._slot_weights[0]
    assert not torch.allclose(sw, torch.ones_like(sw), atol=1e-2)  # Non-unit sensitivity h = sw_i.

    # Exact scalar Joseph equivalence: P' == P * R / (h^2 * P + R).
    prior, r_obs = torch.tensor([[0.8, 0.4]]), 0.05
    p_post = synth.joseph_variance_update(prior, obs_noise_var=r_obs, active_idx=torch.tensor([[0, 1]]))
    expected = (prior * r_obs) / ((sw.unsqueeze(0) ** 2) * prior + r_obs)
    assert torch.allclose(p_post, expected, atol=1e-6)

    # Disjoint active_idx [2, 3]: zero confounder edge & unchanged variance.
    base_biv = torch.zeros(1, 2, 2)
    biv_disjoint = synth.augment_bivector(base_biv, active_idx=torch.tensor([[2, 3]]))
    p_disjoint = synth.joseph_variance_update(prior, obs_noise_var=r_obs, active_idx=torch.tensor([[2, 3]]))
    assert torch.allclose(biv_disjoint[:, 2, :2], torch.zeros(1, 2), atol=1e-7)
    assert torch.allclose(p_disjoint, prior, atol=1e-6)

    # Swapped active_idx [1, 0]: confounder edge weights swap cleanly to [sw[1], sw[0]].
    biv_swap = synth.augment_bivector(base_biv, active_idx=torch.tensor([[1, 0]]))
    assert torch.allclose(biv_swap[0, 2, :2], torch.stack((sw[1], sw[0])), atol=1e-6)


def test_confounder_k5_false_positive_rate_and_centered_simnorm_rankme() -> None:
    """K=5 (5,2,4) i.i.d. noise FP rate < 5% across 50 seeds & centered RankMe separates SimNorm."""
    fp = 0
    for seed in range(50):
        g = torch.Generator().manual_seed(1000 + seed)
        sp, _ = LatentConfounderSynthesizer().inspect_and_synthesize(torch.randn(5, 2, 4, generator=g))
        fp += int(sp > 0)
    assert fp <= 2

    torch.manual_seed(5)
    s_iso = simnorm(torch.randn(32, 4, 8), groups=4)
    s_rank1 = simnorm(torch.randn(32, 4, 1) * torch.randn(1, 1, 8), groups=4)
    assert float(effective_rank(s_iso).item()) > 3.5
    assert float(effective_rank(s_rank1).item()) < 2.0


def test_mps_device_smoke_forward_and_adapt_few_shot() -> None:
    """MPS cross-device parity: forward() & adapt_few_shot() run without float64 crash on Apple Silicon."""
    if not torch.backends.mps.is_available():
        return
    torch.manual_seed(17)
    dev = torch.device("mps")
    layer = CausalSheafLayer(16, n_slots=4, d_slot=8, action_dim=2, k_min=2, k_max=2).to(dev).train()
    h, a = torch.randn(2, 3, 16, device=dev, requires_grad=True), torch.randn(2, 3, 2, device=dev)
    do_mask = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], device=dev)
    out = layer(h, action_emb=a, do_mask=do_mask, compute_losses=True)
    torch.autograd.backward(out.hidden_states.sum() + out.anti_collapse_loss + out.cycle_loss)
    assert out.hidden_states.device.type == "mps" and torch.isfinite(out.anti_collapse_loss)
    assert h.grad is not None and torch.isfinite(h.grad).all()

    h_sup, a_sup = torch.randn(8, 16, device=dev), torch.randn(8, 2, device=dev)
    h_nxt = h_sup + 0.4 * torch.cat((a_sup, torch.zeros(8, 14, device=dev)), dim=-1)
    h_anc, a_anc = torch.randn(2, 16, device=dev), torch.randn(2, 2, device=dev)
    stats = layer.adapt_few_shot(h_sup, a_sup, h_nxt, anchor_h=h_anc, anchor_a=a_anc, steps=20)
    assert not stats["rolled_back"] and layer.transition.verify_base_integrity()
    assert float(stats["anchor_drift"]) < 1e-4
