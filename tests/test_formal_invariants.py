"""Production-bound SymPy formal certificates + negative mutants for CAUSAL-SHEAF-CORE."""

from __future__ import annotations

import math

import sympy as sp
import torch

from causal_wm.multivector import (
    do_surgery,
    make_causal_bivector,
    pga_mul,
    pga_point,
    pga_reverse,
    pga_sandwich,
)

_Pga4 = tuple[sp.Expr, sp.Expr, sp.Expr, sp.Expr]


def _pga_mul_sym(a: _Pga4, b: _Pga4, sign_12_02: int = 1) -> _Pga4:
    """Exact symbolic 2D PGA Cl(2,0,1) geometric product on (1, e12, e01, e02)."""
    a0, a12, a01, a02 = a
    b0, b12, b01, b02 = b
    return (
        sp.simplify(a0 * b0 - a12 * b12),
        sp.simplify(a0 * b12 + a12 * b0),
        sp.simplify(a0 * b01 + a01 * b0 + sign_12_02 * a12 * b02 - a02 * b12),
        sp.simplify(a0 * b02 + a02 * b0 - a12 * b01 + a01 * b12),
    )


def _pga_sandwich_sym(m: _Pga4, p: _Pga4, m_rev: _Pga4, sign_12_02: int = 1) -> _Pga4:
    return _pga_mul_sym(_pga_mul_sym(m, p, sign_12_02=sign_12_02), m_rev, sign_12_02=sign_12_02)


def test_formal_pga_unit_motor_and_production_binding() -> None:
    """Certificate 1: SymPy Cl(2,0,1) M*~M=1 & sandwich distance invariance bound to multivector.py."""
    theta, dx, dy = sp.symbols("theta dx dy", real=True)
    c, s = sp.cos(theta / 2), sp.sin(theta / 2)
    m: _Pga4 = (c, s, dx, dy)
    m_rev: _Pga4 = (c, -s, -dx, -dy)
    assert _pga_mul_sym(m, m_rev) == (sp.Integer(1), sp.Integer(0), sp.Integer(0), sp.Integer(0))

    bad_prod = _pga_mul_sym(m, (c, s, -dx, -dy))
    assert sp.simplify(bad_prod[0] - 1) != 0 and sp.simplify(bad_prod[1]) != 0

    x1, y1, x2, y2 = sp.symbols("x1 y1 x2 y2", real=True)
    p1: _Pga4 = (sp.Integer(0), sp.Integer(1), -y1, x1)
    p2: _Pga4 = (sp.Integer(0), sp.Integer(1), -y2, x2)
    q1, q2 = _pga_sandwich_sym(m, p1, m_rev), _pga_sandwich_sym(m, p2, m_rev)
    assert q1[0] == 0 and q1[1] == 1 and q2[0] == 0 and q2[1] == 1
    d2_before = (x1 - x2) ** 2 + (y1 - y2) ** 2
    d2_after = (q1[3] - q2[3]) ** 2 + ((-q1[2]) - (-q2[2])) ** 2
    assert sp.simplify((d2_after - d2_before).rewrite(sp.exp)) == 0

    # Negative mutant: flipping e12*e02 sign breaks distance invariance.
    q1_b, q2_b = _pga_sandwich_sym(m, p1, m_rev, -1), _pga_sandwich_sym(m, p2, m_rev, -1)
    d2_bad = (q1_b[3] - q2_b[3]) ** 2 + ((-q1_b[2]) - (-q2_b[2])) ** 2
    assert sp.simplify((d2_bad - d2_before).rewrite(sp.exp)) != 0

    # Production binding: cross-check SymPy evaluation directly against causal_wm.multivector!
    subs = {theta: 1.1, dx: 0.4, dy: -0.7, x1: 2.3, y1: -1.5}
    m_t = torch.tensor([math.cos(0.55), math.sin(0.55), 0.4, -0.7], dtype=torch.float32)
    p_t = pga_point(torch.tensor(2.3), torch.tensor(-1.5))
    assert torch.allclose(pga_mul(m_t, pga_reverse(m_t)), torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-5)
    sym_q1 = torch.tensor([float(expr.evalf(subs=subs)) for expr in q1], dtype=torch.float32)
    assert torch.allclose(pga_sandwich(m_t, p_t), sym_q1, atol=1e-5)


def test_formal_bivector_skew_symmetry_and_production_binding() -> None:
    """Certificate 2: B = W - W^T skew-symmetry & batched production make_causal_bivector check."""
    w = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"w_{i}{j}", real=True))
    b = w - w.T
    assert (b + b.T) == sp.zeros(3, 3) and all(sp.simplify(b[i, i]) == 0 for i in range(3))
    w_sym = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"c_{min(i, j)}{max(i, j)}", real=True))
    assert (w_sym - w_sym.T) == sp.zeros(3, 3) and ((w + w.T) + (w + w.T).T) != sp.zeros(3, 3)

    w_num = torch.tensor([[[0.5, 1.2, -0.3], [0.4, 0.9, 0.7], [-0.1, 0.2, 0.8]]], dtype=torch.float32)
    b_prod = make_causal_bivector(w_num)
    subs = {w[i, j]: float(w_num[0, i, j].item()) for i in range(3) for j in range(3)}
    b_sym = torch.tensor([[float(b[i, j].evalf(subs=subs)) for j in range(3)] for i in range(3)])
    assert torch.allclose(b_prod[0], b_sym, atol=1e-6)


def test_formal_pearl_do_surgery_linear_scm_and_production_binding() -> None:
    """Certificate 3: Linear SCM X=(I-A^T)^(-1)U under do(X_k=v) bound to production do_surgery."""
    a01, a12, a03, a13 = sp.symbols("a01 a12 a03 a13", real=True)
    u0, u1, u2, u3, v = sp.symbols("u0 u1 u2 u3 v", real=True)
    a = sp.Matrix([[0, a01, 0, a03], [0, 0, a12, a13], [0, 0, 0, 0], [0, 0, 0, 0]])
    eye4, u_vec = sp.eye(4), sp.Matrix([u0, u1, u2, u3])
    x_obs = (eye4 - a.T).inv() * u_vec

    k = 1
    a_do = a.copy()
    for i in range(4):
        a_do[i, k] = sp.Integer(0)
    u_do = sp.Matrix([u0, v, u2, u3])
    x_do = (eye4 - a_do.T).inv() * u_do
    assert sp.simplify(x_do[k] - v) == 0 and all(sp.diff(x_do[k], uj) == 0 for uj in (u0, u1, u2, u3))
    assert sp.simplify(sp.diff(x_do[2], v) - a12) == 0
    assert sp.simplify(x_do[0] - x_obs[0]) == 0 and sp.diff(x_do[0], v) == 0

    a_bad = a.copy()
    for j in range(4):
        a_bad[k, j] = sp.Integer(0)
    x_bad = (eye4 - a_bad.T).inv() * u_do
    assert sp.simplify(sp.diff(x_bad[2], v) - a12) != 0 and sp.diff(x_bad[k], u0) != 0

    # Production binding: batched do_surgery matches symbolic a_do & zeroes sigma_sq[..., k].
    vals = {a01: 0.8, a12: -1.4, a03: 0.5, a13: 0.9}
    a_num = torch.tensor([[float(a[i, j].evalf(subs=vals)) for j in range(4)] for i in range(4)]).unsqueeze(0)
    a_exp = torch.tensor([[float(a_do[i, j].evalf(subs=vals)) for j in range(4)] for i in range(4)])
    adj_p, biv_p, sig_p = do_surgery(a_num, torch.ones(1, 4), target_slot=k)
    assert torch.allclose(adj_p[0], a_exp, atol=1e-6) and float(sig_p[0, k].item()) == 0.0
    assert torch.allclose(biv_p[0], a_exp - a_exp.T, atol=1e-6)


def test_formal_wald_sprt_bound_and_escrow_monotonicity() -> None:
    """Certificate 4: Wald SPRT bound ln((1-beta)/alpha) > 0 for alpha+beta < 1 & 15/30 Escrow."""
    alpha, delta, eps = sp.symbols("alpha delta eps", positive=True)
    excess = sp.simplify((1 - (1 - alpha - delta)) / alpha - 1)
    assert excess == delta / alpha and sp.ask(sp.Q.positive(excess)) is True
    assert sp.log(1 + excess).is_positive is True

    ratio_bad = sp.simplify((1 - (1 - alpha + eps)) / alpha)
    assert sp.simplify(ratio_bad - (1 - eps / alpha)) == 0
    assert ratio_bad.subs({alpha: sp.Rational(6, 10), eps: sp.Rational(1, 10)}) < 1

    r0, p, loss_trap = sp.symbols("r0 p L", positive=True)
    diff = sp.simplify((r0 - p * loss_trap) - ((1 - p) * r0 - p * loss_trap))
    assert diff == p * r0 and sp.ask(sp.Q.positive(diff)) is True and sp.simplify(diff.subs(p, 0)) == 0

    # Production binding: verify SprtTregPruner bounds & TropicalGovernorPlanner 15/30 escrow directly!
    from causal_wm.contracts import Action, HypothesisSpec
    from causal_wm.planner_tropical import TropicalGovernorPlanner
    from causal_wm.pruner_sprt_treg import SprtTregPruner
    from causal_wm.worlds.base import build_world_state

    pruner = SprtTregPruner(alpha=0.05, beta=0.05)
    assert abs(pruner._tau_del - float(sp.log((1 - sp.Rational(1, 20)) / sp.Rational(1, 20)).evalf())) < 1e-9
    assert pruner._tau_del > 0.0 and pruner._tau_keep < 0.0
    p_t = (1.0, 2.0, 0.5, 2.0, 0.0, 0.0, 2.0, 10.0, 4.0, 0.0, 1.0, 10.0, 5.0, -5.0)
    trap_h = HypothesisSpec("t", "trap_threshold", (0, 1, 2), 3, p_t, 0.0, 0.0)
    st, act = build_world_state((0.0, 0.0, 1.0, 1.0), 0, 0, include_slots=False), Action("step", 0, 1.0)
    val_esc, fail_esc, hit_esc = TropicalGovernorPlanner(True)._rollout_route(trap_h, st, act, 8)
    val_raw, _, _ = TropicalGovernorPlanner(False)._rollout_route(trap_h, st, act, 8)
    assert hit_esc is True and fail_esc == 1.0 and val_esc == 0.0 and val_raw < 0.0
