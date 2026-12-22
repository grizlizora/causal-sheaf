"""SymPy Formal Certificates 5 & 6: ImmuneRegimeGate C^1 Smoothstep & Right-Nullspace Zero-Drift."""

from __future__ import annotations

import sympy as sp
import torch

from causal_wm.neural import ImmuneRegimeGate
from causal_wm.neural.cow_adapter import project_nullspace_grad


def test_cert5_immune_regime_gate_c1_smoothstep_and_mutant() -> None:
    """Cert 5: alpha(u)=3u^2-2u^3 is C^1 monotone on [0,1] with 0 boundary slopes + production binding."""
    u = sp.Symbol("u", real=True)
    alpha = 3 * u**2 - 2 * u**3
    d_alpha = sp.diff(alpha, u)

    assert sp.simplify(alpha.subs(u, 0)) == 0
    assert sp.simplify(alpha.subs(u, 1) - 1) == 0
    assert sp.simplify(d_alpha.subs(u, 0)) == 0
    assert sp.simplify(d_alpha.subs(u, 1)) == 0
    assert sp.simplify(d_alpha - 6 * u * (1 - u)) == 0
    for pt in (sp.Rational(1, 10), sp.Rational(1, 2), sp.Rational(9, 10)):
        assert d_alpha.subs(u, pt) > 0

    # Negative mutant: 2u^2 - u^3 hits endpoints and d(0)=0, yet breaks C^1 slope at u=1.
    alpha_mut = 2 * u**2 - u**3
    assert sp.simplify(alpha_mut.subs(u, 0)) == 0 and sp.simplify(alpha_mut.subs(u, 1) - 1) == 0
    assert sp.simplify(sp.diff(alpha_mut, u).subs(u, 1)) != 0

    # Production binding: exact agreement with Multi-Prototype ImmuneRegimeGate.alpha(x) & 0.0 on anchors.
    torch.manual_seed(11)
    gate = ImmuneRegimeGate(d_in=8)
    anc = torch.randn(32, 8) * 0.2
    ood = torch.randn(16, 8) * 0.2
    ood[:, 0] += 5.0
    assert gate.fit_self_boundary(anc, ood) is True
    assert float(gate.alpha(anc).max().item()) == 0.0
    assert 1 <= int(gate.n_anc.item()) <= 32 and int(gate.n_sup.item()) == 16

    # Single-prototype boundary check: x(t)=(1-t)*a0 + t*s0 hits exact r(t)=t^2/(t^2+(1-t)^2).
    gate1 = ImmuneRegimeGate(d_in=4)
    a0, s0 = torch.tensor([[0.0, 0.0, 0.0, 0.0]]), torch.tensor([[10.0, 0.0, 0.0, 0.0]])
    assert gate1.fit_self_boundary(a0, s0) is True
    tau, dtau = float(gate1.tau_self.item()), float(gate1.delta_tau.item())
    for u_val in (0.0, 0.25, 0.5, 0.75, 1.0):
        r_tgt = max(0.0, min(1.0, tau + u_val * dtau))
        sr = r_tgt ** 0.5
        t_pos = sr / (sr + max(1.0 - r_tgt, 0.0) ** 0.5 + 1e-12)
        x = (1.0 - t_pos) * a0 + t_pos * s0
        got = float(gate1.alpha(x).item())
        expected = float(alpha.subs(u, u_val))
        assert abs(got - expected) < 1e-4, f"u={u_val}: got={got}, expected={expected}"


def test_cert6_right_nullspace_zero_drift_theorem_and_mutant() -> None:
    """Cert 6: P_perp=I-V^T V satisfies P_perp^2=P_perp, V*P_perp=0, (W+dW*P_perp)v=Wv + prod binding."""
    theta = sp.Symbol("theta", real=True)
    c, s = sp.cos(theta), sp.sin(theta)
    # Parametric 2x3 orthonormal row basis V (V @ V.T == I_2).
    v_mat = sp.Matrix([[c, s, 0], [-s, c, 0]])
    assert sp.simplify(v_mat * v_mat.T - sp.eye(2)) == sp.zeros(2, 2)

    p_perp = sp.eye(3) - v_mat.T * v_mat
    assert sp.simplify(p_perp * p_perp - p_perp) == sp.zeros(3, 3)
    assert sp.simplify(v_mat * p_perp) == sp.zeros(2, 3)

    w = sp.Matrix(sp.symbols("w0:6", real=True)).reshape(2, 3)
    dw = sp.Matrix(sp.symbols("d0:6", real=True)).reshape(2, 3)
    coeff = sp.Matrix(sp.symbols("a0:2", real=True))
    v_anc = v_mat.T * coeff  # Arbitrary vector in the anchor span row(V).
    drift = sp.simplify((w + dw * p_perp) * v_anc - w * v_anc)
    assert drift == sp.zeros(2, 1)

    # Negative mutant: under-projected P_mut = I - (1/2) V^T V breaks all three invariants.
    p_mut = sp.eye(3) - sp.Rational(1, 2) * (v_mat.T * v_mat)
    assert sp.simplify(p_mut * p_mut - p_mut) != sp.zeros(3, 3)
    assert sp.simplify(v_mat * p_mut) != sp.zeros(2, 3)
    drift_mut = sp.simplify((w + dw * p_mut) * v_anc - w * v_anc)
    assert drift_mut != sp.zeros(2, 1)

    # Production binding: project_nullspace_grad produces zero anchor drift on real tensors.
    torch.manual_seed(23)
    anc_x = torch.randn(4, 12)
    w_t = torch.randn(6, 12)
    grad_t = torch.randn(6, 12)
    proj = project_nullspace_grad(grad_t, anc_x, ridge=0.0)
    assert float(((w_t + proj) @ anc_x.T - w_t @ anc_x.T).abs().max().item()) < 1e-5
    assert float((proj - grad_t).abs().max().item()) > 1e-2
