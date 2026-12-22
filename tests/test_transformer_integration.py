"""Offline frozen TransformerEncoder integration, fair cycle ablation, invariant_mask & 2D active_idx."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from causal_wm import CausalSheafLayer
from causal_wm.neural import (
    LatentConfounderSynthesizer,
    cycle_consistency_loss,
    detect_invariant_mask,
    invariant_locked_residual,
)


def _frozen_transformer(d_model: int = 64) -> tuple[nn.TransformerEncoder, nn.Linear]:
    enc_layer = nn.TransformerEncoderLayer(
        d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True
    )
    enc = nn.TransformerEncoder(enc_layer, num_layers=2).eval()
    head = nn.Linear(d_model, 16)
    for p in (*enc.parameters(), *head.parameters()):
        p.requires_grad = False
    return enc, head


def test_frozen_transformer_identity_8shot_and_fair_cycle_ablation() -> None:
    """Frozen 2-layer Transformer: zero-gate identity, fair cycle ablation vs Base/MLP, live invariant_mask."""
    torch.manual_seed(42)
    enc, head = _frozen_transformer(d_model=64)
    sheaf_cyc = CausalSheafLayer(
        64, n_slots=8, d_slot=16, action_dim=4, fast_rank=16, k_min=2, k_max=4, use_cycle_loss=True
    )
    sheaf_nocyc = CausalSheafLayer(
        64, n_slots=8, d_slot=16, action_dim=4, fast_rank=16, k_min=2, k_max=4, use_cycle_loss=False
    )
    sheaf_nocyc.load_state_dict(sheaf_cyc.state_dict())
    sheaf_nocyc.transition.base_sha256 = sheaf_nocyc.transition._compute_base_sha256()

    # (a) Exact zero-gate logit identity + eval fast-path skips losses cleanly.
    x_seq = torch.randn(4, 5, 64)
    with torch.no_grad():
        h_base: torch.Tensor = enc(x_seq)
        out_init = sheaf_cyc(h_base)
        assert float((head(out_init.hidden_states) - head(h_base)).abs().max().item()) == 0.0
        assert float(out_init.cycle_loss.item()) > 0.0 and float(sheaf_nocyc(h_base).cycle_loss.item()) == 0.0
        sheaf_cyc.eval()
        out_eval = sheaf_cyc(h_base)
        assert float(out_eval.cycle_loss.item()) == 0.0 and float(out_eval.anti_collapse_loss.item()) == 0.0
        sheaf_cyc.train()
    h_pre = enc(torch.randn(24, 4, 64)).detach()
    for arm in (sheaf_cyc, sheaf_nocyc):
        opt = torch.optim.Adam((*arm.grounder.parameters(), *arm.ungrounder.parameters()), lr=2e-2)
        for _ in range(30):
            opt.zero_grad()
            o_pre = arm(h_pre)
            torch.autograd.backward(o_pre.cycle_loss + 0.1 * o_pre.anti_collapse_loss)
            opt.step()
    with torch.no_grad():
        s_m, perm = sheaf_cyc.grounder(h_base), torch.tensor([3, 7, 1, 5, 0, 6, 2, 4])
        assert float(cycle_consistency_loss(h_base, s_m, sheaf_cyc.ungrounder).item()) < float(
            cycle_consistency_loss(h_base, s_m[:, :, perm, :], sheaf_cyc.ungrounder).item()
        )
    res_mock = torch.cat((torch.full((6, 2, 8), 0.01), torch.full((6, 2, 8), 1.0)), dim=1)
    inv_mask = detect_invariant_mask(res_mock)
    assert inv_mask.tolist() == [1.0, 1.0, 0.0, 0.0]
    d_free, d_lock = invariant_locked_residual(torch.ones(2, 3, 4, 8), inv_mask)
    assert float(d_free[:, :, :2].abs().max().item()) == 0.0 and float(d_lock[:, :, 2:].abs().max().item()) == 0.0
    with torch.no_grad():
        sheaf_cyc.gate.fill_(1.0)
        act_live = torch.ones(4, 5, 4)
        o_locked = sheaf_cyc(h_base, action_emb=act_live, invariant_mask=torch.ones(8))
        o_free = sheaf_cyc(h_base, action_emb=act_live, invariant_mask=torch.zeros(8))
        assert torch.allclose(o_locked.hidden_states, h_base + sheaf_cyc.out_proj.bias, atol=1e-5)
        assert not torch.allclose(o_free.hidden_states, o_locked.hidden_states, atol=1e-5)
        sheaf_cyc.gate.zero_()

    # (c) 8-shot causal shift + anchor preservation vs unadapted Base & Flat Residual MLP.
    with torch.no_grad():
        h_anc, h_sup = enc(torch.randn(2, 1, 64))[:, 0], enc(torch.randn(8, 1, 64))[:, 0]
        h_te = enc(torch.randn(24, 1, 64))[:, 0]
    a_anc, a_sup, a_te = torch.zeros(2, 4), torch.randn(8, 4), torch.randn(24, 4)
    w_shift = torch.randn(64, 4) * 0.6
    h_sup_nxt, h_te_nxt = h_sup + a_sup @ w_shift.T + 0.02 * torch.randn(8, 64), h_te + a_te @ w_shift.T

    ablation: dict[str, tuple[float, float, float, float]] = {}
    for label, layer in (("cycle=True", sheaf_cyc), ("cycle=False", sheaf_nocyc)):
        st = layer.adapt_few_shot(h_sup, a_sup, h_sup_nxt, anchor_h=h_anc, anchor_a=a_anc, steps=50)
        assert not st["rolled_back"] and layer.transition.verify_base_integrity()
        assert float(st["anchor_drift"]) < 1e-4 and layer._last_adapt_idx is not None
        idx = layer._last_adapt_idx
        with torch.no_grad():
            s_te, s_nxt = layer.grounder(h_te.unsqueeze(1)), layer.grounder(h_te_nxt.unsqueeze(1))
            pred_a = layer.predict_next_slots(h_te, a_te)
            mse_a = float(F.mse_loss(pred_a, s_nxt[:, :, idx, :]).item())
            snap_a = layer.transition.fast_a.clone()
            layer.transition.fast_a.zero_()
            mse_b = float(F.mse_loss(layer.predict_next_slots(h_te, a_te), s_nxt[:, :, idx, :]).item())
            layer.transition.fast_a.copy_(snap_a)
            s_full = s_te.clone()
            s_full[:, :, idx, :] = pred_a
            h_rec = float(F.mse_loss(layer.ungrounder(s_full)[:, 0], h_te_nxt).item())
        ablation[label] = (mse_b, mse_a, h_rec, float(st["anchor_drift"]))
        assert mse_a < 0.85 * mse_b
    assert ablation["cycle=True"][2] < ablation["cycle=False"][2]

    flat_mlp = nn.Sequential(nn.Linear(68, 32), nn.ReLU(), nn.Linear(32, 64))
    anc_in, sup_in = torch.cat((h_anc, a_anc), dim=-1), torch.cat((h_sup, a_sup), dim=-1)
    for x_b, y_b, n_st in ((anc_in, h_anc, 60), (sup_in, h_sup_nxt, 35)):
        opt_m = torch.optim.Adam(flat_mlp.parameters(), lr=0.05)
        for _ in range(n_st):
            opt_m.zero_grad()
            torch.autograd.backward(F.mse_loss(flat_mlp(x_b), y_b))
            opt_m.step()
        if n_st == 60:
            with torch.no_grad():
                mlp_anc_ref: torch.Tensor = flat_mlp(anc_in).clone()
    with torch.no_grad():
        mlp_drift = float((flat_mlp(anc_in) - mlp_anc_ref).abs().max().item())
        mlp_te_mse = float(F.mse_loss(flat_mlp(torch.cat((h_te, a_te), dim=-1)), h_te_nxt).item())
    assert mlp_drift > 0.05 and ablation["cycle=True"][3] < 1e-2 * mlp_drift
    assert ablation["cycle=True"][2] < mlp_te_mse

    # OOD do_mask intervention inside Transformer stream (also tests 1D do_mask safety!).
    do_1d = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    sal_do = torch.tensor([[9.0, 8.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]]).expand(4, -1)
    with torch.no_grad():
        o_obs = sheaf_cyc(h_base, slot_saliency=sal_do)
        o_do = sheaf_cyc(h_base, do_mask=do_1d, slot_saliency=sal_do)
    assert torch.allclose(o_do.epistemic_var[:, 0], torch.zeros(4), atol=1e-6)
    assert not torch.allclose(o_do.causal_bivector, o_obs.causal_bivector, atol=1e-5)


def test_heterogeneous_2d_active_idx_predict_correction() -> None:
    """predict_correction aligns heterogeneous 2D [B, k_act] active_idx row-by-row for 3D and 4D inputs."""
    torch.manual_seed(19)
    synth = LatentConfounderSynthesizer()
    u = torch.randn(8, 1, 1) * 2.5
    c = torch.tensor([[[1.3, -0.5, 0.4, 0.2], [-0.4, 0.9, 0.5, -0.2]]])
    assert synth.inspect_and_synthesize(u * c + 0.02 * torch.randn(8, 2, 4), slot_ids=torch.tensor([0, 1]))[0] == 1
    r3, idx_het = torch.randn(3, 2, 4), torch.tensor([[0, 1], [1, 0], [2, 3]])
    c3 = synth.predict_correction(r3, observed_slot=0, active_idx=idx_het)
    assert torch.allclose(c3[0:1], synth.predict_correction(r3[0:1], 0, idx_het[0:1]), atol=1e-6)
    assert torch.allclose(c3[1:2], synth.predict_correction(r3[1:2], 0, idx_het[1:2]), atol=1e-6)
    assert torch.allclose(c3[2], torch.zeros(2, 4), atol=1e-7)
    c4 = synth.predict_correction(r3.unsqueeze(1).expand(3, 2, 2, 4).clone(), 0, idx_het)
    assert torch.allclose(c4[:, 0], c3, atol=1e-6) and torch.allclose(c4[2], torch.zeros(2, 2, 4), atol=1e-7)
