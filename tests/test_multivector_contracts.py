"""Contract & algebraic invariant tests for 2D PGA Cl(2,0,1) & Pearl do(X) surgery (U3, U4)."""

from __future__ import annotations

import math

import torch

from causal_wm import WORLDS
from causal_wm.multivector import (
    do_surgery,
    make_causal_bivector,
    pga_exp,
    pga_lie_residual,
    pga_log,
    pga_motor_from_pose,
    pga_mul,
    pga_normalize,
    pga_point,
    pga_reverse,
    pga_sandwich,
    sheaf_coboundary_residual,
    update_shift_alarm,
)
from causal_wm.worlds import episode_rng


def test_pga_unit_motor_and_sandwich_equivariance() -> None:
    """Verify M*~M = 1, sandwich composition, and exact rigid-motion distance invariance."""
    m1 = pga_motor_from_pose(0.7, 1.5, -2.25)
    m2 = pga_motor_from_pose(-1.1, -0.8, 3.1)
    unit_check = pga_mul(m1, pga_reverse(m1))
    expected_id = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    assert torch.allclose(unit_check, expected_id, atol=1e-5)

    p_a = pga_point(torch.tensor(1.0), torch.tensor(-0.5))
    p_b = pga_point(torch.tensor(-2.0), torch.tensor(3.5))
    seq = pga_sandwich(m2, pga_sandwich(m1, p_a))
    comp = pga_sandwich(pga_mul(m2, m1), p_a)
    assert torch.allclose(seq, comp, atol=1e-5)

    pa_t, pb_t = pga_sandwich(m1, p_a), pga_sandwich(m1, p_b)
    dist_orig = math.hypot(1.0 - (-2.0), -0.5 - 3.5)
    dist_moved = math.hypot(float(pa_t[3] - pb_t[3]), float((-pa_t[2]) - (-pb_t[2])))
    assert abs(dist_orig - dist_moved) < 1e-4


def test_pga_log_exp_roundtrip_and_left_invariance() -> None:
    """Verify exp(log(M)) = M for positive & negative angles and left-invariant Lie residual."""
    for angle in (-1.35, -1e-9, 0.0, 0.85, 2.1):
        m = pga_motor_from_pose(angle, 0.9, -1.4)
        recon = pga_exp(pga_log(m))
        assert torch.allclose(recon, pga_normalize(m), atol=1e-5)

    m_obs = pga_motor_from_pose(0.4, 1.0, 2.0)
    m_pred = pga_motor_from_pose(-0.3, 1.5, 1.2)
    g_frame = pga_motor_from_pose(1.2, -3.0, 0.7)
    r_raw = pga_lie_residual(m_obs, m_pred)
    r_shifted = pga_lie_residual(pga_mul(g_frame, m_obs), pga_mul(g_frame, m_pred))
    assert torch.allclose(r_raw, r_shifted, atol=1e-4)
    assert torch.isfinite(r_raw)


def test_causal_bivector_skew_symmetry_and_correlation_rejection() -> None:
    """Falsifiable U4 oracle: directed graph -> B=-B^T; symmetric correlation -> B == 0."""
    directed = torch.tensor([[0.0, 1.2, 0.0], [0.0, 0.0, -0.8], [0.3, 0.0, 0.0]])
    biv = make_causal_bivector(directed)
    assert torch.allclose(biv, -biv.T, atol=1e-6)
    assert torch.allclose(torch.diag(biv), torch.zeros(3), atol=1e-6)

    sym_corr = torch.tensor([[1.0, 0.9, 0.4], [0.9, 1.0, 0.7], [0.4, 0.7, 1.0]])
    biv_sym = make_causal_bivector(sym_corr)
    assert torch.allclose(biv_sym, torch.zeros((3, 3)), atol=1e-6)


def test_pearl_do_surgery_mutilates_incoming_only() -> None:
    """Verify do(X_k) cuts incoming Pa(k)->k, preserves outgoing & non-descendants, sigma_k^2=0."""
    adj = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 0.8, 0.0],
            [0.0, 0.0, 0.0, 1.1],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    sigma_sq = torch.tensor([0.2, 0.4, 0.5, 0.3])
    adj_do, biv_do, sig_do = do_surgery(adj, sigma_sq, target_slot=1)
    assert torch.allclose(adj_do[:, 1], torch.zeros(4))
    assert torch.allclose(adj_do[1, :], adj[1, :])
    assert torch.allclose(adj_do[0, 3], adj[0, 3])
    assert float(sig_do[1].item()) == 0.0
    assert float(sig_do[0].item()) == float(sigma_sq[0].item())
    assert torch.allclose(biv_do, -biv_do.T, atol=1e-6)


def test_sheaf_shift_alarm_and_cross_seed_determinism() -> None:
    """Verify coboundary residual alarm, zero NaN/Inf, and deterministic blake2b replay."""
    m0 = pga_motor_from_pose(0.0, 1.0, 0.0)
    m1 = pga_motor_from_pose(0.0, -1.0, 0.0)
    res_zero = sheaf_coboundary_residual(m0, m0, torch.tensor(1.0), torch.tensor(1.0))
    res_shift = sheaf_coboundary_residual(m0, m1, torch.tensor(1.0), torch.tensor(-1.0))
    assert float(res_zero.item()) < 1e-6
    assert float(res_shift.item()) > 4.0

    kappa = update_shift_alarm(torch.tensor(0.0), res_shift, gamma=0.7)
    assert torch.isfinite(kappa) and float(kappa.item()) == float(res_shift.item())

    r1 = episode_rng(2026, "hybrid_lockbox", 7, "check").normal(size=5)
    r2 = episode_rng(2026, "hybrid_lockbox", 7, "check").normal(size=5)
    assert torch.allclose(torch.tensor(r1), torch.tensor(r2))
    for name in WORLDS.names():
        w1, w2 = WORLDS.create(name), WORLDS.create(name)
        b1 = w1.generate_episode(master_seed=101, episode_id=3, support_shots=8)
        b2 = w2.generate_episode(master_seed=101, episode_id=3, support_shots=8)
        assert b1.eval_start.features == b2.eval_start.features
        assert b1.target_slot == b2.target_slot
