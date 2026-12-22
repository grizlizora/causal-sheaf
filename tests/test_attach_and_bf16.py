"""Tests for bfloat16/checkpoints, strict autoregressive causality, 1-line attach_to_model & tamper guards."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from causal_wm import WORLDS, CausalSheafAgent, CausalSheafLayer, attach_to_model, load_augmented_model
from causal_wm.knee_governor import adaptive_knee_horizon
from causal_wm.neural import simnorm

_REPO_ROOT = Path(__file__).resolve().parent.parent


class _TupleBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return (self.proj(x), None)


class _MockGPT2(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.config, self.transformer = SimpleNamespace(n_embd=d), nn.Module()
        self.transformer.h = nn.ModuleList([_TupleBlock(d) for _ in range(3)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.transformer.h:  # type: ignore[union-attr]
            x = blk(x)[0]
        return x


class _MockQwenOmni(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(thinker_config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=d)))
        self.thinker, self.thinker.model = nn.Module(), nn.Module()
        self.thinker.model.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(4)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.thinker.model.layers:  # type: ignore[union-attr]
            x = blk(x)
        return x


def test_bfloat16_forward_adapt_simnorm_guard_and_portable_checkpoint(tmp_path: Path) -> None:
    """bfloat16 forward + adapt_few_shot + portable checkpoint reload + simnorm d_slot==groups guard."""
    torch.manual_seed(13)
    sn = simnorm(torch.randn(4, 4), groups=4)
    assert not torch.allclose(sn, torch.ones_like(sn), atol=1e-2)
    layer = CausalSheafLayer(24, n_slots=4, d_slot=8, action_dim=2, k_min=2, k_max=2).to(torch.bfloat16)
    assert layer.transition.verify_base_integrity()
    h, a = torch.randn(2, 3, 24, dtype=torch.bfloat16), torch.randn(2, 3, 2, dtype=torch.bfloat16)
    out = layer(h, action_emb=a)
    assert out.hidden_states.dtype == torch.bfloat16 and torch.allclose(out.hidden_states, h, atol=1e-5)
    h_sup, a_sup = torch.randn(8, 24, dtype=torch.bfloat16), torch.randn(8, 2, dtype=torch.bfloat16)
    h_nxt = h_sup + 0.5 * torch.cat((a_sup, torch.zeros(8, 22, dtype=torch.bfloat16)), dim=-1)
    h_anc, a_anc = torch.randn(2, 24, dtype=torch.bfloat16), torch.zeros(2, 2, dtype=torch.bfloat16)
    st = layer.adapt_few_shot(h_sup, a_sup, h_nxt, anchor_h=h_anc, anchor_a=a_anc, steps=20)
    assert not st["rolled_back"] and layer.transition.verify_base_integrity() and float(st["anchor_drift"]) < 1e-4
    reloaded = CausalSheafLayer.from_checkpoint(layer.save_checkpoint(tmp_path / "bf16.pt"), map_location="cpu")
    assert reloaded.transition.verify_base_integrity() and reloaded.gate.dtype == torch.bfloat16
    with torch.no_grad():
        assert torch.equal(layer(h, action_emb=a).hidden_states, reloaded(h, action_emb=a).hidden_states)


def test_strict_autoregressive_causality_zero_future_leakage() -> None:
    """causal_temporal=True guarantees exact 0.0 diff at tokens <= t when token t+1 is perturbed."""
    torch.manual_seed(21)
    layer = CausalSheafLayer(24, n_slots=8, d_slot=8, action_dim=0, k_min=2, k_max=4)
    with torch.no_grad():
        layer.gate.fill_(1.0)
        layer.transition.fast_a.normal_(0.0, 0.25)
    h = torch.randn(2, 4, 24)
    h_pert = h.clone()
    h_pert[:, 3] += 5.0
    with torch.no_grad():
        o1, o2, o_t0 = layer(h, causal_temporal=True), layer(h_pert, causal_temporal=True), layer(h[:, :1])
    assert float((o1.hidden_states[:, :3] - o2.hidden_states[:, :3]).abs().max().item()) == 0.0
    assert float((o1.hidden_states[:, 3] - o2.hidden_states[:, 3]).abs().max().item()) > 1e-3
    assert torch.allclose(o1.hidden_states[:, :1], o_t0.hidden_states, atol=1e-5)


def test_attach_save_load_nonzero_gate_and_tamper_rejection(tmp_path: Path) -> None:
    """1-line attach_to_model on 3 architectures, non-zero gate=0.5 reload parity & SHA-256 tamper guard."""
    torch.manual_seed(33)
    enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True), 2).eval()
    models: list[tuple[str, nn.Module, torch.dtype, str]] = [
        ("gpt2", _MockGPT2(32).eval(), torch.float32, "transformer.h"),
        ("omni", _MockQwenOmni(32).to(torch.bfloat16).eval(), torch.bfloat16, "thinker.model.layers"),
        ("enc", enc, torch.float32, "layers"),
    ]
    for name, model, dt, expected_path in models:
        x = torch.randn(2, 4, 32, dtype=dt)
        with torch.no_grad():
            base_y = model(x)
        handle = attach_to_model(model, n_slots=8, d_slot=8, fast_rank=8)
        assert handle.block_path == expected_path and handle.sheaf.transition.verify_base_integrity()
        assert all(not p.requires_grad for p in model.parameters())
        with torch.no_grad():
            assert float((model(x) - base_y).abs().max().item()) == 0.0 and handle.last_output is not None
            handle.sheaf.gate.fill_(0.5)
            handle.sheaf.transition.fast_a.normal_(0.0, 0.2)
            active_y = model(x)
            assert not torch.allclose(active_y, base_y, atol=1e-4)
        out_dir = handle.save(tmp_path / f"adapter_{name}")
        handle.detach()
        reloaded = load_augmented_model(model, out_dir)
        assert reloaded.block_path == expected_path and reloaded.sheaf.transition.verify_base_integrity()
        with torch.no_grad():
            assert torch.allclose(model(x), active_y, atol=1e-4)
        reloaded.detach()

    m_path = tmp_path / "adapter_gpt2" / "causal_sheaf_manifest.json"
    orig = json.loads(m_path.read_text(encoding="utf-8"))
    for key, bad_val in (("base_sha256", "0" * 64), ("d_model", 999)):
        m_path.write_text(json.dumps({**orig, key: bad_val}), encoding="utf-8")
        pytest.raises(ValueError, load_augmented_model, _MockGPT2(32).eval(), m_path.parent)


def test_core_audit_fixes_and_external_benchmark_dry_run(tmp_path: Path) -> None:
    """Verify linear-curve knee guard, agent.fit() reset & 4/4 suite --dry-run with OOD & Rollbacks."""
    w, ag = WORLDS.create("confounded_forge"), CausalSheafAgent()
    b0 = w.generate_episode(master_seed=1, episode_id=0, support_shots=8)
    ag.fit(b0, lambda s, a: w.step(s, a))
    ag._planner._cow_anchors.add(((0.0,), 0, 0, 1.0))
    ag._prober.precision = 9.0
    ag.fit(b0, lambda s, a: w.step(s, a))
    assert adaptive_knee_horizon((1.0, 2.0, 3.0, 4.0, 5.0), 5) == 5 and len(ag._planner._cow_anchors) == 0
    assert ag._prober.precision != 9.0
    out_json = tmp_path / "suite_report.json"
    cmd = [sys.executable, str(_REPO_ROOT / "benchmarks/run_external_suite.py"), "--dry-run", "--device",
           "cpu", "--shots", "8", "--seeds", "9001,9002", "--out-json", str(out_json)]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert "Arm C OOD" in proc.stdout and "Rollbacks" in proc.stdout and out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert {r["benchmark"] for r in data} == {"cladder", "corr2cause", "causal_arc", "clevrer", "esc50"}
    assert all(r["status"] == "OK" and r["arms"]["causal_sheaf"]["base_sha256_ok"] for r in data)
    assert all(int(r["arms"]["causal_sheaf"]["rolled_back_total"]) == 0
               and float(r["arms"]["causal_sheaf"]["anchor_drift_mean"]) < 1e-4 for r in data)
