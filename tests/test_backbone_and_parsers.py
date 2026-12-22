"""Tests for CLADDER CSV + text_encoder, CausalARC nested 2D-grid JSON (0 exec) & high-dim LLM Arm C."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common.adapters import evaluate_three_arms  # noqa: E402
from benchmarks.common.media_loaders import load_causal_arc_local, load_clevrer_local  # noqa: E402
from benchmarks.common.reporting import assert_disjoint_ids  # noqa: E402
from benchmarks.common.splits import build_dry_shift_split  # noqa: E402
from benchmarks.common.text_loaders import load_cladder_local, load_corr2cause_local  # noqa: E402


def _custom_enc(dim: int = 64) -> torch.Tensor:
    return torch.zeros(dim)


def test_cladder_csv_custom_encoder_max_samples_and_cache_ignore(tmp_path: Path) -> None:
    """CLADDER HF CSV in data/ loads with custom text_encoder, ignores .cache/ & honors max_samples."""
    d_dir = tmp_path / "cladder"
    (d_dir / ".cache" / "huggingface").mkdir(parents=True)
    (d_dir / ".cache" / "huggingface" / "junk.csv").write_text("bad,col\n1,2\n", encoding="utf-8")
    (d_dir / "data").mkdir(parents=True)
    with (d_dir / "data" / "test-balanced-v1.5.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "prompt", "label", "graph_id", "story_id", "rung"])
        w.writeheader()
        for i in range(40):
            w.writerow({
                "id": str(i), "prompt": f"story {i} prompt", "label": " yes " if i % 2 == 0 else " no ",
                "graph_id": f"g{i % 4}", "story_id": f"st_{i // 2:02d}", "rung": "3" if i >= 30 else "1",
            })
    calls: list[int] = []

    def _enc(texts: list[str]) -> torch.Tensor:
        calls.append(len(texts))
        g = torch.Generator().manual_seed(len(texts) + 7)
        return torch.randn(len(texts), 64, generator=g)

    sp = load_cladder_local(d_dir, shots=4, text_encoder=_enc, max_samples=10)
    assert sp is not None and sp.train_x.shape == (10, 64) and sp.test_x.shape[1] == 64
    assert sp.ood_x.shape[0] <= 10 and sum(calls) <= 30
    assert_disjoint_ids(sp.train_ids, sp.test_ids)


def test_causal_arc_nested_2d_grid_json_zero_exec_and_disjoint_scms(tmp_path: Path) -> None:
    """CausalARC nested 2D-grid JSON parses strictly as numeric grids (hostile 'scm' never exec'd)."""
    arc_dir = tmp_path / "causal_arc" / "static_evaluation_set" / "v0" / "counting"
    arc_dir.mkdir(parents=True)
    (tmp_path / "causal_arc" / ".cache").mkdir(parents=True)
    (tmp_path / "causal_arc" / ".cache" / "meta.json").write_text('{"format_version": 1}', encoding="utf-8")
    (arc_dir / "task_solutions.json").write_text('{"bad": {}}', encoding="utf-8")

    payload: dict[str, object] = {}
    for s_idx in range(8):
        g_in = [[(s_idx + r + c) % 5 for c in range(4)] for r in range(4)]
        g_out = [[(s_idx + r) % 4 for _ in range(3)] for r in range(3)]
        payload[f"SCM_{s_idx:02d}"] = {
            "scm": "raise RuntimeError('must not exec')",
            "train": [{"input": g_in, "output": g_out} for _ in range(3)],
            "test": [{"input": g_in, "output": g_out}],
        }
    (arc_dir / "causal_arc_counting.json").write_text(json.dumps(payload), encoding="utf-8")

    sp = load_causal_arc_local(tmp_path / "causal_arc", shots=4, max_samples=12)
    assert sp is not None and sp.task_type == "regression"
    assert sp.train_x.shape[1] == 24 and sp.test_x.shape[1] == 24 and sp.ood_x.shape[1] == 24
    assert torch.isfinite(sp.train_x).all() and torch.isfinite(sp.train_y).all()
    assert_disjoint_ids(sp.train_ids, sp.test_ids)


def test_high_dim_llm_arm_c_and_encoder_plumbing(tmp_path: Path) -> None:
    """evaluate_three_arms runs cleanly at high LLM dimension d_in=256 with capped d_slot & low drift."""
    sp = build_dry_shift_split("llm256", seed=9001, shots=8, d=256, task_type="binary")
    arms = evaluate_three_arms(sp, seed=9001, shots=8, device="cpu", metric_name="accuracy")
    c = arms["causal_sheaf"]
    assert c.base_sha256_ok is True and c.rolled_back == 0 and c.anchor_drift < 1e-4

    # Verify CLEVRER and Corr2Cause honor custom text_encoder + max_samples cleanly.
    clev_dir = tmp_path / "clevrer"
    clev_dir.mkdir()
    scenes = [
        {"scene_index": i, "questions": [
            {"question_type": "descriptive", "question": f"q{i}", "answer": "yes" if i % 2 == 0 else "no"},
            {"question_type": "counterfactual", "question": f"cf{i}", "choices": [
                {"choice": "ok", "answer": "correct"}, {"choice": "no", "answer": "wrong"},
            ]},
        ]}
        for i in range(20)
    ]
    (clev_dir / "val.json").write_text(json.dumps(scenes), encoding="utf-8")
    sp_c = load_clevrer_local(clev_dir, shots=4, text_encoder=lambda ts: torch.ones(len(ts), 48), max_samples=8)
    assert sp_c is not None and sp_c.train_x.shape == (8, 48) and sp_c.ood_x.shape[1] == 48

    c2c_dir = tmp_path / "corr2cause"
    c2c_dir.mkdir()
    for fname, n, pref in (("dev.csv", 12, "d"), ("test.csv", 14, "t")):
        with (c2c_dir / fname).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["id", "input", "label"])
            w.writeheader()
            for i in range(n):
                w.writerow({"id": f"{pref}{i}", "input": f"inp {pref}{i}", "label": str(i % 2)})
    sp_c2c = load_corr2cause_local(
        c2c_dir, shots=4, text_encoder=lambda ts: torch.ones(len(ts), 48), max_samples=8
    )
    assert sp_c2c is not None and sp_c2c.train_x.shape == (8, 48)
