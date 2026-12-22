"""Unit & integration tests for cross-donor mathematical hybrids (Cayley-Hodge, Equilibration, Quorum)."""

from __future__ import annotations

import math

import numpy as np
import torch

from causal_wm.agent import CausalSheafAgent
from causal_wm.neural.cayley_hodge import (
    cayley_bivector_step,
    cycle_reversibility_residual,
    hodge_decompose_bivector,
)
from causal_wm.neural.cycle_bridge import detect_invariant_mask
from causal_wm.neural.equilibration import (
    bar_overlap,
    pow2_col_equilibrated_tikhonov,
    pow2_row_equilibrate,
    robust_inv_scale,
    surgical_row_repair,
)
from causal_wm.version_space import sheaf_quorum_fuse, solve_ess_beta
from causal_wm.worlds import evaluate_world
from causal_wm.worlds.lockbox import HybridLockbox


def test_cayley_norm_reversibility_and_do_mask_invariance() -> None:
    """Cayley step preserves exact norm, reverses via -B, and keeps intervened slots bit-invariant."""
    torch.manual_seed(41)
    raw = torch.randn(2, 4, 6, 6)
    biv = 0.5 * (raw - raw.transpose(-1, -2))
    x = torch.randn(2, 4, 6, 8)
    y = cayley_bivector_step(biv, x)
    assert float((y.norm(dim=(-2, -1)) - x.norm(dim=(-2, -1))).abs().max().item()) < 1e-6
    assert float(cycle_reversibility_residual(biv, x).item()) < 1e-6

    do_m = torch.zeros(2, 4, 6)
    do_m[:, :, 1] = 1.0
    do_m[:, :, 4] = 1.0
    y_do = cayley_bivector_step(biv, x, do_m_t=do_m)
    assert torch.equal(y_do[:, :, 1, :], x[:, :, 1, :])
    assert torch.equal(y_do[:, :, 4, :], x[:, :, 4, :])
    assert float((y_do.norm(dim=(-2, -1)) - x.norm(dim=(-2, -1))).abs().max().item()) < 1e-6


def test_hodge_decomposition_orthogonality_and_pythagoras() -> None:
    """Discrete Hodge decomposition B = B_grad + B_cyc satisfies exact orthogonality & Pythagoras."""
    torch.manual_seed(42)
    raw = torch.randn(3, 5, 5)
    biv = 0.5 * (raw - raw.transpose(-1, -2))
    phi, b_grad, b_cyc = hodge_decompose_bivector(biv)
    assert phi.shape == (3, 5)
    assert float((b_grad + b_cyc - biv).abs().max().item()) < 1e-6
    inner = (b_grad * b_cyc).sum(dim=(-2, -1))
    assert float(inner.abs().max().item()) < 1e-6
    n_tot = biv.pow(2).sum(dim=(-2, -1))
    n_sum = b_grad.pow(2).sum(dim=(-2, -1)) + b_cyc.pow(2).sum(dim=(-2, -1))
    assert float((n_tot - n_sum).abs().max().item()) < 1e-5


def test_pow2_equilibration_nullspace_tikhonov_and_bar_overlap() -> None:
    """Pow2 row eq preserves ker(H); col eq Tikhonov blocks 100:1 anchor leak; BAR overlap in [0,1]."""
    torch.manual_seed(43)
    h = torch.randn(4, 8, dtype=torch.float64)
    h[0] *= 1e4
    h[1] *= 1e-4
    h_eq, scales = pow2_row_equilibrate(h)
    assert bool((scales > 0.0).all())
    _, _, vh_orig = torch.linalg.svd(h, full_matrices=True)
    _, _, vh_eq = torch.linalg.svd(h_eq, full_matrices=True)
    null_orig, null_eq = vh_orig[4:], vh_eq[4:]
    assert float((h_eq @ null_orig.T).abs().max().item()) < 1e-10
    assert float((h @ null_eq.T).abs().max().item()) < 1e-8

    h_skew = torch.tensor([[100.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    p_tikh = pow2_col_equilibrated_tikhonov(h_skew, mu=1e4)
    eigs = torch.linalg.eigvalsh(p_tikh)
    assert float(eigs.min().item()) > 0.0 and float(eigs.max().item()) <= 1.0 + 1e-12
    grad = torch.ones(1, 2, dtype=torch.float64)
    leak = (grad @ p_tikh @ h_skew.T).abs()
    assert float(leak.max().item()) < 1e-3

    aniso = torch.randn(64, 4)
    aniso[:, 0] *= 10.0
    inv_s = robust_inv_scale(aniso)
    assert abs(float(inv_s.mean().item()) - 1.0) < 1e-5 and float(inv_s[0].item()) < 0.3 * float(inv_s[1].item())

    same = torch.randn(32)
    assert bar_overlap(same, same) > 0.99
    assert bar_overlap(torch.zeros(32), torch.full((32,), 50.0)) < 1e-4


def test_surgical_row_repair_preserves_compliant_rows() -> None:
    """Surgical row repair scales only violating rows and leaves compliant rows bit-unchanged."""
    delta = torch.arange(1, 13, dtype=torch.float32).view(4, 3)
    row_drift = torch.tensor([1e-6, 1e-2, 5e-5, 2e-1], dtype=torch.float32)
    repaired = surgical_row_repair(delta, row_drift, anchor_tol=1e-4)
    assert torch.equal(repaired[0], delta[0])
    assert torch.equal(repaired[2], delta[2])
    assert float((repaired[1] - delta[1] * (0.9 * 1e-4 / 1e-2)).abs().max().item()) < 1e-6
    assert float((repaired[3] - delta[3] * (0.9 * 1e-4 / 2e-1)).abs().max().item()) < 1e-6


def test_ess_tempering_quorum_split_and_hybrid_lockbox_k8() -> None:
    """ESS tempering enforces ESS>=sqrt(M), quorum catches 50/50 split, Lockbox K=8 hits JPR=1.0."""
    lw = np.array([0.0, -8.0, -9.0, -10.0], dtype=np.float64)
    w = solve_ess_beta(lw)
    ess = 1.0 / float(np.sum(w * w))
    assert ess >= math.sqrt(len(lw)) - 1e-6 and abs(float(np.sum(w)) - 1.0) < 1e-9

    preds_split = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float64)
    w_unif = np.full(4, 0.25, dtype=np.float64)
    _, e_dir, quorum_ok = sheaf_quorum_fuse(preds_split, w_unif)
    assert quorum_ok is False and e_dir > 10.0

    metrics = evaluate_world(
        HybridLockbox(), CausalSheafAgent, master_seed=9001, n_episodes=20, support_shots=8
    )
    assert metrics.jpr == 1.0, f"Expected HybridLockbox K=8 JPR == 1.000, got {metrics.jpr:.3f}"


def test_detect_invariant_mask_median_robustness_against_100x_spike() -> None:
    """Median reference in detect_invariant_mask ignores a single-slot 100x residual spike."""
    res = torch.ones(8, 6, 4)
    res[:, 0, :] = 0.05  # Truly invariant low-residual slot.
    res[:, 5, :] = 100.0  # Single-slot 100x outlier spike.
    mask = detect_invariant_mask(res, tol_scale=0.35)
    assert float(mask[0].item()) == 1.0
    assert float(mask[1].item()) == 0.0 and float(mask[5].item()) == 0.0
