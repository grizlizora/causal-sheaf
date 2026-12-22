"""Honest Continual Few-Shot UCI Optical Split-Digits evaluator (0..7 anchors -> K=8/class unseen 8..9)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.common.external_cpu_data import UCIDigitsDataset
from benchmarks.common.reporting import assert_disjoint_ids
from causal_wm import CausalSheafLayer


def _mean_std(vals: list[float]) -> tuple[float, float]:
    n = max(len(vals), 1)
    m = sum(vals) / float(n)
    return m, math.sqrt(sum((v - m) ** 2 for v in vals) / float(n))


def _train_base_0_to_7(
    x_tr: torch.Tensor, y_tr: torch.Tensor, seed: int, dev: torch.device, g: torch.Generator
) -> tuple[nn.Module, nn.Linear]:
    torch.manual_seed(seed)
    enc = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU()).to(dev)
    head = nn.Linear(64, 10).to(dev)
    opt = torch.optim.AdamW([*enc.parameters(), *head.parameters()], lr=4e-3, weight_decay=1e-4)
    for _ in range(180):
        bi = torch.randint(0, len(x_tr), (128,), generator=g)
        opt.zero_grad()
        torch.autograd.backward(F.cross_entropy(head(enc(x_tr[bi])), y_tr[bi]))
        opt.step()
    enc.eval()
    head.eval()
    for p in (*enc.parameters(), *head.parameters()):
        p.requires_grad = False
    return enc, head


def eval_uci_split_digits(
    ds: UCIDigitsDataset | None, seeds: tuple[int, ...] = (9001, 9002, 9003, 9004, 9005),
    shots: int = 8, device: str = "cpu",
) -> dict[str, Any]:
    """Compare Base, Flat Adapter, Replay+L2, and CausalSheafLayer on real UCI Split-Digits (0 offset)."""
    if ds is None:
        return {"status": "MISSING_DATA"}
    dev = torch.device(device)
    old_idx, new_idx = torch.where(ds.y < 8)[0], torch.where(ds.y >= 8)[0]
    assert_disjoint_ids([ds.sample_ids[int(i)] for i in old_idx], [ds.sample_ids[int(i)] for i in new_idx])
    arms: dict[str, list[tuple[float, float, float, bool]]] = {
        k: [] for k in ("base_frozen", "flat_adapter", "replay_l2", "causal_sheaf")
    }
    for seed in seeds:
        g = torch.Generator().manual_seed(seed)
        op = old_idx[torch.randperm(len(old_idx), generator=g)]
        o_tr, o_te = op[:964], op[964:]
        sup_l, nte_l = [], []
        for cls in (8, 9):
            ci = torch.where(ds.y == cls)[0]
            cp = ci[torch.randperm(len(ci), generator=g)]
            sup_l.append(cp[:shots])
            nte_l.append(cp[shots:])
        sup_i, nte_i = torch.cat(sup_l), torch.cat(nte_l)
        enc, head = _train_base_0_to_7(ds.x[o_tr].to(dev), ds.y[o_tr].to(dev), seed, dev, g)
        anc_i = torch.cat([o_tr[ds.y[o_tr] == c][:8] for c in range(8)])
        xa, xo, yo = ds.x[anc_i].to(dev), ds.x[o_te].to(dev), ds.y[o_te].to(dev)
        xs, ys, xn, yn = ds.x[sup_i].to(dev), ds.y[sup_i].to(dev), ds.x[nte_i].to(dev), ds.y[nte_i].to(dev)
        with torch.no_grad():
            ha, ho, hs, hn = enc(xa), enc(xo), enc(xs), enc(xn)
            ref_a = head(ha).clone()
            arms["base_frozen"].append((
                float((head(hn).argmax(-1) == yn).float().mean()),
                float((head(ho).argmax(-1) == yo).float().mean()), 0.0, True,
            ))
        for name, use_l2 in (("flat_adapter", False), ("replay_l2", True)):
            torch.manual_seed(seed + (11 if use_l2 else 7))
            ad = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 64)).to(dev)
            nn.init.zeros_(ad[2].weight)  # type: ignore[arg-type]
            nn.init.zeros_(ad[2].bias)  # type: ignore[arg-type]
            opt_a, p0 = torch.optim.Adam(ad.parameters(), lr=3e-2), [p.detach().clone() for p in ad.parameters()]
            for _ in range(80):
                opt_a.zero_grad()
                loss = F.cross_entropy(head(hs + ad(hs)), ys)
                if use_l2:
                    l2_reg = sum((p - q).pow(2).sum() for p, q in zip(ad.parameters(), p0, strict=True))
                    loss = loss + 0.5 * F.mse_loss(head(ha + ad(ha)), ref_a) + 0.01 * l2_reg
                torch.autograd.backward(loss)
                opt_a.step()
            with torch.no_grad():
                arms[name].append((
                    float((head(hn + ad(hn)).argmax(-1) == yn).float().mean()),
                    float((head(ho + ad(ho)).argmax(-1) == yo).float().mean()),
                    float((head(ha + ad(ha)) - ref_a).abs().max().item()), True,
                ))
        torch.manual_seed(seed + 19)
        sheaf = CausalSheafLayer(d_model=64, n_slots=4, d_slot=48, fast_rank=16, k_min=2, k_max=4).to(dev)
        with torch.no_grad():
            sheaf.gate.fill_(1.0)
            sheaf.out_proj.bias.zero_()
            sheaf.biv_q.weight.zero_()
        sheaf.eval()
        for p in sheaf.parameters():
            p.requires_grad = False
        delta = torch.zeros_like(hs, requires_grad=True)
        opt_d = torch.optim.Adam([delta], lr=0.15)
        for _ in range(50):
            opt_d.zero_grad()
            torch.autograd.backward(F.cross_entropy(head(hs + delta), ys) + 0.02 * delta.pow(2).mean())
            opt_d.step()
        sheaf.adapt_few_shot(
            hs.unsqueeze(1), None, (hs + delta.detach()).unsqueeze(1),
            anchor_h=ha.unsqueeze(1), steps=140, anchor_tol=1e-4, mode="hidden",
        )
        with torch.no_grad():
            hc_n = sheaf(hn.unsqueeze(1), compute_losses=False).hidden_states[:, 0]
            hc_o = sheaf(ho.unsqueeze(1), compute_losses=False).hidden_states[:, 0]
            hc_a = sheaf(ha.unsqueeze(1), compute_losses=False).hidden_states[:, 0]
            arms["causal_sheaf"].append((
                float((head(hc_n).argmax(-1) == yn).float().mean()),
                float((head(hc_o).argmax(-1) == yo).float().mean()),
                float((head(hc_a) - ref_a).abs().max().item()), sheaf.transition.verify_base_integrity(),
            ))
    summary = {
        k: {
            "new_acc": _mean_std([r[0] for r in rows]), "old_acc": _mean_std([r[1] for r in rows]),
            "anchor_drift": _mean_std([r[2] for r in rows]), "sha256_ok": all(r[3] for r in rows),
        } for k, rows in arms.items()
    }
    return {"status": "OK", "seeds": len(seeds), "shots_per_class": shots, "arms": summary}
