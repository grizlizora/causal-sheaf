"""Zero-leakage 4-arm residual-stream evaluator in full R^D + native-D integrity check."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from causal_wm import CausalSheafLayer


def _mean_std(vals: list[float]) -> tuple[float, float]:
    n = max(len(vals), 1)
    m = sum(vals) / float(n)
    return m, math.sqrt(sum((v - m) ** 2 for v in vals) / float(n))


def _fit_mlp_adapter(
    z_sup_l: torch.Tensor, z_sup_n: torch.Tensor, z_anc_l: torch.Tensor, seed: int, use_replay: bool
) -> nn.Sequential:
    torch.manual_seed(seed)
    d_proj = int(z_sup_l.shape[-1])
    ad = nn.Sequential(nn.Linear(d_proj, 32), nn.GELU(), nn.Linear(32, d_proj))
    nn.init.zeros_(ad[2].weight)  # type: ignore[arg-type]
    nn.init.zeros_(ad[2].bias)  # type: ignore[arg-type]
    opt = torch.optim.Adam(ad.parameters(), lr=2e-2)
    p0 = [p.detach().clone() for p in ad.parameters()]
    for _ in range(80):
        opt.zero_grad()
        loss = F.mse_loss(z_sup_l + ad(z_sup_l), z_sup_n)
        if use_replay:
            l2_reg = sum((p - q).pow(2).sum() for p, q in zip(ad.parameters(), p0, strict=True))
            loss = loss + 0.5 * F.mse_loss(ad(z_anc_l), torch.zeros_like(z_anc_l)) + 0.01 * l2_reg
        torch.autograd.backward(loss)
        opt.step()
    ad.eval()
    return ad


def _make_sheaf(d_model: int, n_slots: int, d_slot: int, fast_rank: int, seed: int, **kw: Any) -> CausalSheafLayer:
    torch.manual_seed(seed)
    layer = CausalSheafLayer(d_model=d_model, n_slots=n_slots, d_slot=d_slot, fast_rank=fast_rank, **kw)
    with torch.no_grad():
        layer.gate.fill_(1.0)
        layer.out_proj.bias.zero_()
        layer.biv_q.weight.zero_()
    layer.eval()
    for p in layer.parameters():
        p.requires_grad = False
    return layer


def evaluate_ndif_transitions(
    h_l: torch.Tensor, h_next: torch.Tensor, slices: dict[str, slice],
    seeds: tuple[int, ...] = (9001, 9002, 9003, 9004, 9005),
) -> dict[str, Any]:
    """Evaluate 4 arms on normalized (h_l, h_{l+1}) in full R^D + native-D integrity check."""
    hl, hn = h_l.detach().cpu().float(), h_next.detach().cpu().float()
    d_full = int(hl.shape[-1])
    s_anc = max(float(torch.sqrt((hl[slices["anc"]] ** 2).mean()).item()), 1e-6)
    hl, hn = hl / s_anc, hn / s_anc
    h_anc_l, h_anc_n = hl[slices["anc"]], hn[slices["anc"]]
    h_ho_l = hl[slices["ho"]]
    h_sup_l, h_sup_n = hl[slices["sup"]], hn[slices["sup"]]
    h_te_l, h_te_n = hl[slices["test"]], hn[slices["test"]]

    # Shared orthonormal SVD subspace fit STRICTLY on training-side states (ho/test untouched).
    d_proj = min(48, d_full)
    train_cat = torch.cat((h_anc_l, h_anc_n, h_sup_l, h_sup_n), dim=0).to(dtype=torch.float64)
    _, _, vh = torch.linalg.svd(train_cat, full_matrices=False)
    p_mat = vh[:d_proj].T.to(dtype=torch.float32)
    z_anc_l, z_ho_l = h_anc_l @ p_mat, h_ho_l @ p_mat
    z_sup_l, z_sup_n, z_te_l = h_sup_l @ p_mat, h_sup_n @ p_mat, h_te_l @ p_mat

    def _score(yp_te: torch.Tensor, yp_ho: torch.Tensor, yp_anc: torch.Tensor, ok: bool) -> tuple[float, ...]:
        yh_te = h_te_l + (yp_te - z_te_l) @ p_mat.T
        yh_ho = h_ho_l + (yp_ho - z_ho_l) @ p_mat.T
        yh_anc = h_anc_l + (yp_anc - z_anc_l) @ p_mat.T
        nov_mse = float(F.mse_loss(yh_te, h_te_n).item())
        nov_cos = float(F.cosine_similarity(yh_te - h_te_l, h_te_n - h_te_l, dim=-1, eps=1e-8).mean().item())
        ho_pres_mse = float(F.mse_loss(yh_ho, h_ho_l).item())
        ho_drift = float((yh_ho - h_ho_l).abs().max().item())
        cal_drift = float((yh_anc - h_anc_l).abs().max().item())
        return (nov_mse, nov_cos, ho_pres_mse, ho_drift, cal_drift, 1.0 if ok else 0.0)

    arms: dict[str, list[tuple[float, ...]]] = {
        k: [] for k in ("base_frozen", "flat_adapter", "replay_l2", "causal_sheaf")
    }
    for seed in seeds:
        arms["base_frozen"].append(_score(z_te_l, z_ho_l, z_anc_l, True))
        for name, use_rep in (("flat_adapter", False), ("replay_l2", True)):
            ad = _fit_mlp_adapter(z_sup_l, z_sup_n, z_anc_l, seed + (11 if use_rep else 7), use_rep)
            with torch.no_grad():
                arms[name].append(_score(z_te_l + ad(z_te_l), z_ho_l + ad(z_ho_l), z_anc_l + ad(z_anc_l), True))
        sheaf = _make_sheaf(d_proj, n_slots=4, d_slot=32, fast_rank=16, seed=seed + 19, k_min=2, k_max=4)
        sheaf.adapt_few_shot(
            z_sup_l.unsqueeze(1), None, z_sup_n.unsqueeze(1),
            anchor_h=z_anc_l.unsqueeze(1), steps=80, anchor_tol=1e-4, mode="hidden",
        )
        with torch.no_grad():
            y_te = sheaf(z_te_l.unsqueeze(1), compute_losses=False).hidden_states[:, 0]
            y_ho = sheaf(z_ho_l.unsqueeze(1), compute_losses=False).hidden_states[:, 0]
            y_anc = sheaf(z_anc_l.unsqueeze(1), compute_losses=False).hidden_states[:, 0]
            arms["causal_sheaf"].append(_score(y_te, y_ho, y_anc, sheaf.transition.verify_base_integrity()))

    # Fast native-D integrity check directly at full residual dimension D.
    native = _make_sheaf(d_full, n_slots=8, d_slot=16, fast_rank=8, seed=seeds[0] + 31)
    nat_st = native.adapt_few_shot(
        h_sup_l.unsqueeze(1), None, h_sup_n.unsqueeze(1),
        anchor_h=h_anc_l.unsqueeze(1), steps=20, anchor_tol=1e-4, mode="hidden",
    )
    with torch.no_grad():
        nat_anc = native(h_anc_l.unsqueeze(1), compute_losses=False).hidden_states[:, 0]
        nat_drift = float((nat_anc - h_anc_l).abs().max().item())
    summary = {
        k: {
            "novel_mse": _mean_std([r[0] for r in rows]), "novel_cos": _mean_std([r[1] for r in rows]),
            "ho_pres_mse": _mean_std([r[2] for r in rows]), "ho_drift": _mean_std([r[3] for r in rows]),
            "anchor_drift": _mean_std([r[4] for r in rows]), "sha256_ok": all(r[5] > 0.5 for r in rows),
        } for k, rows in arms.items()
    }
    return {
        "d_full": d_full, "d_proj": d_proj, "s_anc_rms": round(s_anc, 6), "seeds": len(seeds),
        "arms": summary, "native_d_anchor_drift": nat_drift,
        "native_d_rolled_back": bool(nat_st["rolled_back"]),
        "native_d_sha256_ok": native.transition.verify_base_integrity(),
    }
