"""SymPy Formal Certificates 5, 6 & 7: C^2 Quintic Gate, Right-Nullspace & Cayley Orthogonal Transport."""

from __future__ import annotations

import sympy as sp
import torch

from causal_wm.neural import ImmuneRegimeGate
from causal_wm.neural.cayley_hodge import cayley_bivector_step, cycle_reversibility_residual
from causal_wm.neural.cow_adapter import project_nullspace_grad


def test_cert5_immune_regime_gate_c2_quintic_and_mutant() -> None:
    """Cert 5: alpha(u)=10u^3-15u^4+6u^5 is C^2 monotone on [0,1] + cubic mutant + production binding."""
    u = sp.Symbol("u", real=True)
    alpha = 10 * u**3 - 15 * u**4 + 6 * u**5
    d1, d2 = sp.diff(alpha, u), sp.diff(alpha, u, 2)

    assert sp.simplify(alpha.subs(u, 0)) == 0 and sp.simplify(alpha.subs(u, 1) - 1) == 0
    assert sp.simplify(d1.subs(u, 0)) == 0 and sp.simplify(d1.subs(u, 1)) == 0
    assert sp.simplify(d2.subs(u, 0)) == 0 and sp.simplify(d2.subs(u, 1)) == 0
    assert sp.simplify(d1 - 30 * u**2 * (1 - u) ** 2) == 0
    for pt in (sp.Rational(1, 10), sp.Rational(1, 2), sp.Rational(9, 10)):
        assert d1.subs(u, pt) > 0

    # Negative mutant: old cubic 3u^2 - 2u^3 satisfies C^1 but breaks C^2 curvature at both endpoints.
    alpha_mut = 3 * u**2 - 2 * u**3
    assert sp.simplify(sp.diff(alpha_mut, u).subs(u, 0)) == 0
    assert sp.simplify(sp.diff(alpha_mut, u, 2).subs(u, 0)) != 0
    assert sp.simplify(sp.diff(alpha_mut, u, 2).subs(u, 1)) != 0

    # Production binding: exact agreement with ImmuneRegimeGate.alpha(x) & 0.0 on all anchors.
    torch.manual_seed(11)
    gate = ImmuneRegimeGate(d_in=8)
    anc, ood = torch.randn(32, 8) * 0.2, torch.randn(16, 8) * 0.2
    ood[:, 0] += 5.0
    assert gate.fit_self_boundary(anc, ood) is True
    assert float(gate.alpha(anc).max().item()) == 0.0
    assert 1 <= int(gate.n_anc.item()) <= 32 and int(gate.n_sup.item()) == 16

    gate1 = ImmuneRegimeGate(d_in=4)
    a0, s0 = torch.tensor([[0.0, 0.0, 0.0, 0.0]]), torch.tensor([[10.0, 0.0, 0.0, 0.0]])
    assert gate1.fit_self_boundary(a0, s0) is True
    tau, dtau = float(gate1.tau_self.item()), float(gate1.delta_tau.item())
    for u_val in (0.0, 0.25, 0.5, 0.75, 1.0):
        r_tgt = max(0.0, min(1.0, tau + u_val * dtau))
        sr = r_tgt**0.5
        t_pos = sr / (sr + max(1.0 - r_tgt, 0.0) ** 0.5 + 1e-12)
        x = (1.0 - t_pos) * a0 + t_pos * s0
        got = float(gate1.alpha(x).item())
        assert abs(got - float(alpha.subs(u, u_val))) < 1e-4


def test_cert6_right_nullspace_zero_drift_theorem_and_mutant() -> None:
    """Cert 6: P_perp=I-V^T V satisfies P_perp^2=P_perp, V*P_perp=0, (W+dW*P_perp)v=Wv + prod binding."""
    theta = sp.Symbol("theta", real=True)
    c, s = sp.cos(theta), sp.sin(theta)
    v_mat = sp.Matrix([[c, s, 0], [-s, c, 0]])
    assert sp.simplify(v_mat * v_mat.T - sp.eye(2)) == sp.zeros(2, 2)

    p_perp = sp.eye(3) - v_mat.T * v_mat
    assert sp.simplify(p_perp * p_perp - p_perp) == sp.zeros(3, 3)
    assert sp.simplify(v_mat * p_perp) == sp.zeros(2, 3)

    w = sp.Matrix(sp.symbols("w0:6", real=True)).reshape(2, 3)
    dw = sp.Matrix(sp.symbols("d0:6", real=True)).reshape(2, 3)
    v_anc = v_mat.T * sp.Matrix(sp.symbols("a0:2", real=True))
    assert sp.simplify((w + dw * p_perp) * v_anc - w * v_anc) == sp.zeros(2, 1)

    p_mut = sp.eye(3) - sp.Rational(1, 2) * (v_mat.T * v_mat)
    assert sp.simplify(p_mut * p_mut - p_mut) != sp.zeros(3, 3)
    assert sp.simplify(v_mat * p_mut) != sp.zeros(2, 3)
    assert sp.simplify((w + dw * p_mut) * v_anc - w * v_anc) != sp.zeros(2, 1)

    torch.manual_seed(23)
    anc_x, w_t, grad_t = torch.randn(4, 12), torch.randn(6, 12), torch.randn(6, 12)
    proj = project_nullspace_grad(grad_t, anc_x, ridge=0.0)
    assert float(((w_t + proj) @ anc_x.T - w_t @ anc_x.T).abs().max().item()) < 1e-5
    assert float((proj - grad_t).abs().max().item()) > 1e-2


def test_cert7_cayley_orthogonal_transport_and_euler_mutant() -> None:
    """Cert 7: C(B)=(I-B/2)^-1(I+B/2) is orthogonal & time-reversible; Euler I+B strictly inflates norm."""
    b, x0, x1 = sp.symbols("b x0 x1", real=True)
    bm = sp.Matrix([[0, b], [-b, 0]])
    eye = sp.eye(2)
    c_pos = (eye - sp.Rational(1, 2) * bm).inv() * (eye + sp.Rational(1, 2) * bm)
    c_neg = (eye + sp.Rational(1, 2) * bm).inv() * (eye - sp.Rational(1, 2) * bm)
    xv = sp.Matrix([x0, x1])

    assert sp.simplify(c_pos.T * c_pos - eye) == sp.zeros(2, 2)
    assert sp.simplify((c_pos * xv).dot(c_pos * xv) - xv.dot(xv)) == 0
    assert sp.simplify(c_neg * c_pos - eye) == sp.zeros(2, 2)

    # Negative mutant: 1st-order Euler (I + B) satisfies ||(I+B)x||^2 = (1 + b^2)||x||^2 > ||x||^2.
    euler = eye + bm
    norm_diff = sp.simplify((euler * xv).dot(euler * xv) - xv.dot(xv))
    assert sp.simplify(norm_diff - b**2 * (x0**2 + x1**2)) == 0
    assert norm_diff.subs({b: sp.Rational(1, 2), x0: 1, x1: 0}) > 0

    # Production binding: cayley_bivector_step preserves exact norm & time-reversibility.
    torch.manual_seed(31)
    raw = torch.randn(2, 3, 4, 4)
    biv = 0.5 * (raw - raw.transpose(-1, -2))
    x = torch.randn(2, 3, 4, 8)
    y = cayley_bivector_step(biv, x)
    n_x, n_y = x.norm(dim=(-2, -1)), y.norm(dim=(-2, -1))
    assert float((n_y - n_x).abs().max().item()) < 1e-5
    assert float(cycle_reversibility_residual(biv, x).item()) < 1e-5
