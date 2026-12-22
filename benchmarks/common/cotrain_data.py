"""Deterministic confounded causal SCM sequence generator for Phase-1 Co-Training + Phase-2 Few-Shot."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from benchmarks.common.reporting import assert_disjoint_ids


@dataclass(frozen=True)
class CoTrainDataset:
    """Disjoint Phase-1 (train/anchor) & Phase-2 (support/test/flipped-OOD) SCM sequence dataset."""

    train_x: torch.Tensor
    train_y: torch.Tensor
    train_do: torch.Tensor
    anchor_x: torch.Tensor
    anchor_y: torch.Tensor
    support_x: torch.Tensor
    support_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    ood_x: torch.Tensor
    ood_y: torch.Tensor
    train_ids: tuple[str, ...]
    test_ids: tuple[str, ...]


def _sample_scm_block(
    g: torch.Generator, n: int, seq_len: int, w_causal: torch.Tensor, v_spur: torch.Tensor,
    v_ux: torch.Tensor, regime_cue: torch.Tensor, spur_sign: float, do_prob: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate [N, T, 16] sequences: dims 0..4 spurious Z(U), 4..8 causal X, 8..12 regime, 12..16 do."""
    u = torch.randn(n, 1, 1, generator=g)
    do_mask = (torch.rand(n, seq_len, generator=g) < do_prob).float()
    eps_x = torch.randn(n, seq_len, 4, generator=g)
    x_causal = (1.0 - do_mask.unsqueeze(-1)) * (0.65 * u * v_ux.view(1, 1, 4)) + eps_x
    for t in range(1, seq_len):
        keep = 1.0 - do_mask[:, t : t + 1]
        x_causal[:, t] = keep * (0.4 * x_causal[:, t - 1]) + 0.9 * x_causal[:, t]
    z_spur = spur_sign * 1.5 * u * v_spur.view(1, 1, 4) + 0.1 * torch.randn(n, seq_len, 4, generator=g)
    cue = regime_cue.view(1, 1, 4).expand(n, seq_len, 4) + 0.03 * torch.randn(n, seq_len, 4, generator=g)
    do_feat = do_mask.unsqueeze(-1).expand(n, seq_len, 4)
    seq_x = torch.cat((z_spur, x_causal, cue, do_feat), dim=-1)
    # True causal outcome Y depends on X_last @ w_causal (+ confounder U on non-intervened last step).
    score = (x_causal[:, -1] @ w_causal) + (1.0 - do_mask[:, -1:]) * (0.4 * u[:, 0, :])
    return seq_x, (score > 0.0).float(), do_mask


def generate_cotrain_dataset(seed: int, shots: int = 8, seq_len: int = 6) -> CoTrainDataset:
    """Build strictly disjoint Phase-1 & Phase-2 confounded SCM worlds with flipped-OOD stress test."""
    g = torch.Generator().manual_seed(seed)
    v_spur = torch.randn(4, generator=g)
    v_spur = v_spur / v_spur.norm().clamp_min(1e-6)
    v_ux = torch.randn(4, generator=g)
    v_ux = v_ux / v_ux.norm().clamp_min(1e-6)

    # Phase-1 spans 3 distinct SCM families (basis of R^4) so representations preserve causal dims.
    tr_xs, tr_ys, tr_dos, anc_xs, anc_ys = [], [], [], [], []
    w_bank = torch.linalg.qr(torch.randn(4, 4, generator=g))[0] * 1.8
    for m_idx in range(3):
        cue_m = torch.zeros(4)
        cue_m[m_idx] = 1.5
        wm = w_bank[:, m_idx : m_idx + 1]
        tx, ty, tdo = _sample_scm_block(g, 120, seq_len, wm, v_spur, v_ux, cue_m, +1.0, 0.35)
        ax, ay, _ = _sample_scm_block(g, 16, seq_len, wm, v_spur, v_ux, cue_m, +1.0, 0.0)
        tr_xs.append(tx)
        tr_ys.append(ty)
        tr_dos.append(tdo)
        anc_xs.append(ax)
        anc_ys.append(ay)
    tr_x, tr_y, tr_do = torch.cat(tr_xs, 0), torch.cat(tr_ys, 0), torch.cat(tr_dos, 0)
    anc_x, anc_y = torch.cat(anc_xs, 0), torch.cat(anc_ys, 0)

    # Phase-2: unseen shifted SCM family (4th orthogonal regime + sign-flipped/rotated causal law).
    cue_p2 = torch.tensor([0.0, 0.0, 0.0, 1.5])
    w_p2 = -0.8 * w_bank[:, 0:1] + 0.9 * w_bank[:, 3:4]
    sup_x, sup_y, _ = _sample_scm_block(g, shots, seq_len, w_p2, v_spur, v_ux, cue_p2, +1.0, 0.25)
    te_x, te_y, _ = _sample_scm_block(g, 128, seq_len, w_p2, v_spur, v_ux, cue_p2, +1.0, 0.0)
    ood_x, ood_y, _ = _sample_scm_block(g, 128, seq_len, w_p2, v_spur, v_ux, cue_p2, -1.0, 0.0)

    train_ids = tuple(f"p1_scm_{seed}_{i}" for i in range(tr_x.shape[0]))
    test_ids = tuple(f"p2_scm_{seed}_{i}" for i in range(te_x.shape[0]))
    assert_disjoint_ids(train_ids, test_ids)
    return CoTrainDataset(
        tr_x, tr_y, tr_do, anc_x, anc_y, sup_x, sup_y, te_x, te_y, ood_x, ood_y, train_ids, test_ids
    )
