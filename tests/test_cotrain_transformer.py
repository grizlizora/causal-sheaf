"""Tests for live bivector/epistemic wiring, C^1 ImmuneRegimeGate & Phase-1/2 Transformer benchmark."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

from causal_wm import CausalSheafLayer
from causal_wm.neural import ImmuneRegimeGate

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common.cotrain_data import generate_cotrain_dataset  # noqa: E402
from benchmarks.common.reporting import assert_disjoint_ids  # noqa: E402
from benchmarks.run_cotrain_transformer import format_cotrain_table, run_cotrain_benchmark  # noqa: E402


def _spur_causal_cov(x: torch.Tensor) -> torch.Tensor:
    z, xc = x[:, -1, :4], x[:, -1, 4:8]
    zc, xcc = z - z.mean(0, keepdim=True), xc - xc.mean(0, keepdim=True)
    return (zc.T @ xcc) / float(max(x.shape[0] - 1, 1))


def test_cotrain_dataset_disjoint_ids_and_flipped_ood() -> None:
    """Generated Phase-1 and Phase-2 SCM families are disjoint, finite & flip Z-X correlation on OOD."""
    ds = generate_cotrain_dataset(seed=9001, shots=8)
    assert_disjoint_ids(ds.train_ids, ds.test_ids)
    assert ds.support_x.shape == (8, 6, 16) and ds.ood_x.shape == (128, 6, 16) and ds.anchor_x.shape[0] >= 16
    for t in (
        ds.train_x, ds.train_y, ds.train_do, ds.anchor_x, ds.anchor_y,
        ds.support_x, ds.support_y, ds.test_x, ds.test_y, ds.ood_x, ds.ood_y,
    ):
        assert torch.isfinite(t).all()
    ref_cov = _spur_causal_cov(ds.anchor_x)
    c_te = float((_spur_causal_cov(ds.test_x) * ref_cov).sum().item())
    c_ood = float((_spur_causal_cov(ds.ood_x) * ref_cov).sum().item())
    assert c_te > 0.0 and c_ood < 0.0, f"Expected test>0 and ood<0, got test={c_te:.3f}, ood={c_ood:.3f}"


def test_live_bivector_epistemic_do_mask_wiring_and_strict_causality() -> None:
    """Verify biv_q/var_head grads flow from h_out, do_mask alters h_out & causality has 0 future leak."""
    torch.manual_seed(7)
    layer = CausalSheafLayer(d_model=24, n_slots=4, d_slot=16, action_dim=0, k_min=2, k_max=4)
    with torch.no_grad():
        layer.gate.fill_(1.0)
        layer.transition.fast_a.normal_(0.0, 0.2)
    h = torch.randn(2, 5, 24, requires_grad=True)
    out = layer(h, compute_losses=False)
    torch.autograd.backward(out.hidden_states.sum())
    assert layer.biv_q.weight.grad is not None and float(layer.biv_q.weight.grad.abs().max().item()) > 1e-6
    assert layer.var_head.weight.grad is not None and float(layer.var_head.weight.grad.abs().max().item()) > 1e-6

    m = torch.tensor([1.0, 0.0, 0.0, 0.0])
    with torch.no_grad():
        h_obs = layer(h.detach(), compute_losses=False).hidden_states
        h_do = layer(h.detach(), do_mask=m, compute_losses=False).hidden_states
        assert not torch.allclose(h_obs, h_do, atol=1e-5)
        h_pert = h.detach().clone()
        h_pert[:, -1] += 4.0
        h_p = layer(h_pert, compute_losses=False).hidden_states
        assert float((h_p[:, :-1] - h_obs[:, :-1]).abs().max().item()) == 0.0


def test_immune_regime_gate_and_3d_hidden_adaptation() -> None:
    """ImmuneRegimeGate yields exact 0.0 on all anchors, >0.5 on OOD & halves 3D hidden MSE."""
    torch.manual_seed(42)
    gate = ImmuneRegimeGate(d_in=32)
    anc_g = torch.randn(40, 32) * 0.5
    anc_g[:, 16:] = 0.0
    ood_g = torch.randn(16, 32) * 0.5
    ood_g[:, :16] = 0.0
    assert gate.fit_self_boundary(anc_g, ood_g) is True
    assert float(gate.alpha(anc_g).max().item()) == 0.0
    assert float(gate.alpha(ood_g).mean().item()) > 0.5

    layer = CausalSheafLayer(d_model=16, n_slots=2, d_slot=48, action_dim=0, fast_rank=16, k_min=2, k_max=2)
    with torch.no_grad():
        layer.gate.fill_(1.0)
        layer.out_proj.bias.zero_()
    layer.eval()
    anc = torch.zeros(2, 6, 16)
    anc[:, :, :6] = torch.randn(2, 6, 6)
    sup = torch.zeros(8, 6, 16)
    sup[:, :, 6:] = torch.randn(8, 6, 10)
    tgt = sup + sup[:, :, 6:12] @ torch.randn(6, 16) * 0.35
    st = layer.adapt_few_shot(sup, None, tgt, anchor_h=anc, steps=120, anchor_tol=1e-4, mode="hidden")
    assert not st["rolled_back"] and st["base_sha256_ok"] is True
    assert float(st["loss_after"]) < 0.5 * float(st["loss_before"])
    assert float(st["anchor_drift"]) <= 1e-4 and layer.transition.verify_base_integrity()


def test_cotrain_transformer_fast_smoke_fairness_and_anchor_guard(tmp_path: Path) -> None:
    """Fast CPU smoke run verifies params_vanilla >= params_sheaf, SHA-256 OK, Pre->Post & low drift."""
    out_json = tmp_path / "cotrain_smoke.json"
    summary = run_cotrain_benchmark(
        seeds=(9001,), shots=8, device="cpu", fast=True, out_json=str(out_json)
    )
    assert summary.params_vanilla >= summary.params_sheaf
    assert summary.train_ids_count > 0 and summary.test_ids_count > 0
    assert out_json.is_file() and len(json.loads(out_json.read_text(encoding="utf-8"))["arms"]) == 3
    for arm_name, stats in summary.arms.items():
        for k, v in stats.items():
            if isinstance(v, float):
                assert math.isfinite(v), f"Non-finite {arm_name}.{k}={v}"
    sheaf = summary.arms["causal_sheaf_cotrained"]
    assert sheaf["base_sha256_ok"] is True and float(sheaf["anchor_drift_mean"]) <= 1e-3
    md = format_cotrain_table(summary)
    assert "Arm C Pre -> Post" in md and "vanilla_flat_adapter" in md
