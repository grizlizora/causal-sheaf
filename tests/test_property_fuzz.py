"""100-case deterministic property/fuzz test suite for do_surgery, CausalSheafLayer & offline MISSING_DATA."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from causal_wm import CausalSheafLayer
from causal_wm.multivector import do_surgery, make_causal_bivector

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.run_cpu_external_proof import run_external_cpu_proof  # noqa: E402


def _descendants(adj: np.ndarray, start: int) -> set[int]:
    vis: set[int] = set()
    stack = [start]
    while stack:
        u = stack.pop()
        for v in range(adj.shape[0]):
            if abs(float(adj[u, v])) > 1e-12 and v not in vis:
                vis.add(v)
                stack.append(v)
    return vis


def test_50_random_dag_do_surgery_and_bivector_properties() -> None:
    """50 deterministic random DAG fuzz cases: do_surgery severs column k, preserves non-descendants & skew."""
    rng = np.random.default_rng(2026)
    for _case in range(50):
        n = int(rng.integers(3, 9))
        w_np = np.triu(rng.normal(0.0, 1.0, size=(n, n)), k=1) * (rng.random((n, n)) < 0.6)
        w = torch.tensor(w_np, dtype=torch.float32)
        sig = torch.tensor(rng.uniform(0.1, 2.0, size=(n,)), dtype=torch.float32)
        k = int(rng.integers(0, n))
        adj_do, biv_do, sig_do = do_surgery(w, sig, k)
        assert adj_do.shape == (n, n) and sig_do.shape == (n,) and biv_do.shape == (n, n)
        assert float(adj_do[:, k].abs().max().item()) == 0.0
        assert float(sig_do[k].item()) == 0.0
        assert torch.allclose(adj_do[k, :], w[k, :], atol=1e-6)
        desc = _descendants(w_np, k) | {k}
        for i in range(n):
            for j in range(n):
                if j not in desc:
                    assert abs(float(adj_do[i, j] - w[i, j])) < 1e-6
        biv = make_causal_bivector(adj_do)
        assert torch.allclose(biv, biv_do, atol=1e-6)
        assert torch.allclose(biv, -biv.T, atol=1e-6)
        assert float(torch.diag(biv).abs().max().item()) == 0.0


def test_50_sheaf_layer_edge_cases_fuzz_and_single_gate_invariant() -> None:
    """50 deterministic fuzz cases: B=1/T=1, rank=0 anchors, NaN/Inf rollback, masks, B=1 broadcast."""
    for case in range(50):
        torch.manual_seed(500 + case)
        d_model = 8 if case % 3 == 0 else (16 if case % 3 == 1 else 24)
        n_slots = 2 if case % 4 == 0 else (4 if case % 4 == 1 else 6)
        d_slot = 8 if case % 2 == 0 else 16
        act_dim = 0 if case % 2 == 0 else 3
        b_sz = 1 if case < 15 else (2 if case < 35 else 3)
        t_len = 1 if case % 5 == 0 else (3 if case % 5 < 3 else 4)
        layer = CausalSheafLayer(
            d_model=d_model, n_slots=n_slots, d_slot=d_slot, action_dim=act_dim,
            fast_rank=4, k_min=1, k_max=n_slots,
        )
        # Single CoWFastLinear.regime_gate invariant (no duplicate d_model x d_model gate on sheaf!).
        assert not hasattr(layer, "regime_gate")
        assert hasattr(layer.transition, "regime_gate")
        with torch.no_grad():
            layer.gate.fill_(0.5)
        h = torch.randn(b_sz, t_len, d_model)
        a = torch.randn(b_sz, t_len, act_dim) if act_dim > 0 else None

        if case % 5 == 0:
            # All-zero vs all-one do_mask.
            o0 = layer(h, action_emb=a, do_mask=torch.zeros(b_sz, n_slots), compute_losses=False)
            o1 = layer(h, action_emb=a, do_mask=torch.ones(b_sz, n_slots), compute_losses=False)
            assert torch.isfinite(o0.hidden_states).all() and torch.isfinite(o1.hidden_states).all()
            assert float(o1.epistemic_var.abs().max().item()) == 0.0
            assert float(o1.causal_bivector.abs().max().item()) == 0.0
        elif case % 5 == 1:
            # Broadcast (1, n_slots) mask across batch B >= 1.
            m1 = torch.zeros(1, n_slots)
            m1[0, 0] = 1.0
            ob = layer(h, action_emb=a, do_mask=m1, compute_losses=False)
            assert ob.hidden_states.shape == h.shape and torch.isfinite(ob.hidden_states).all()
        elif case % 5 == 2:
            # Rank=0 all-zero anchors in adapt_few_shot(mode='hidden') must stay finite.
            layer.eval()
            anc0 = torch.zeros(4, t_len, d_model)
            a_anc = torch.zeros(4, t_len, act_dim) if act_dim > 0 else None
            st = layer.adapt_few_shot(
                h, a, h + 0.05, anchor_h=anc0, anchor_a=a_anc, steps=5, anchor_tol=1e-4, mode="hidden"
            )
            assert st["base_sha256_ok"] is True and torch.isfinite(layer.transition.fast_a).all()
        elif case % 5 == 3:
            # Hostile NaN/Inf target triggers deterministic rollback + accurate gate_active state.
            layer.eval()
            fa_before = layer.transition.fast_a.detach().clone()
            bad_tgt = h.clone()
            bad_tgt[0, -1, 0] = float("nan") if case % 2 == 0 else float("inf")
            st = layer.adapt_few_shot(h, a, bad_tgt, anchor_h=h, anchor_a=a, steps=3, mode="hidden")
            assert st["rolled_back"] is True and st["base_sha256_ok"] is True
            assert st["gate_active"] is bool(layer.transition.regime_gate.active.item())
            assert torch.equal(layer.transition.fast_a, fa_before)
        else:
            # Strict causality check across random shapes.
            o = layer(h, action_emb=a, causal_temporal=True, compute_losses=False)
            assert o.hidden_states.shape == h.shape and torch.isfinite(o.hidden_states).all()
            if t_len > 1:
                hp = h.clone()
                hp[:, -1] += 3.0
                op = layer(hp, action_emb=a, causal_temporal=True, compute_losses=False)
                assert float((op.hidden_states[:, :-1] - o.hidden_states[:, :-1]).abs().max().item()) == 0.0


def test_external_cpu_proof_offline_missing_data_honesty(tmp_path: Path) -> None:
    """Offline mode emits honest MISSING_DATA + verifies anchor_h=None gate reset & bf16 margin."""
    rep = run_external_cpu_proof(device="cpu", offline=True, cache_dir=tmp_path, shots=4)
    assert rep["zero_posthoc_offset"] is True
    assert rep["asia"]["status"] == "OK" and float(rep["asia"]["anchor_drift_max"]) <= 1e-4
    assert rep["sachs"]["status"] == "MISSING_DATA"
    assert rep["uci_split_digits"]["status"] == "MISSING_DATA"

    # Anchor-less hidden adaptation resets any stale OOD regime_gate; bf16 keeps exact 0.0 on anchors.
    torch.manual_seed(91)
    layer = CausalSheafLayer(d_model=12, n_slots=2, d_slot=12, fast_rank=4, k_min=2, k_max=2).to(torch.bfloat16)
    with torch.no_grad():
        layer.gate.fill_(1.0)
    layer.eval()
    anc = torch.zeros(12, 1, 12, dtype=torch.bfloat16)
    anc[:, :, :6] = torch.randn(12, 1, 6, dtype=torch.bfloat16) * 0.3
    sup = torch.zeros(6, 1, 12, dtype=torch.bfloat16)
    sup[:, :, 6:] = torch.randn(6, 1, 6, dtype=torch.bfloat16) * 0.3 + 3.0
    assert layer.transition.regime_gate.fit_self_boundary(anc.reshape(-1, 12), sup.reshape(-1, 12)) is True
    assert float(layer.transition.regime_gate.alpha(anc.reshape(-1, 12)).max().item()) == 0.0
    st = layer.adapt_few_shot(sup, None, sup + 0.1, anchor_h=None, steps=3, mode="hidden")
    assert st["gate_active"] is False and bool(layer.transition.regime_gate.active.item()) is False
