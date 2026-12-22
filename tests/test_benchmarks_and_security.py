"""Tests for real local dataset parsers, distinct OOD splits, MISSING_DATA fail-closed & live Arm C."""

from __future__ import annotations

import csv
import json
import struct
import sys
import wave
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common.adapters import evaluate_three_arms  # noqa: E402
from benchmarks.common.media_loaders import (  # noqa: E402
    _clevrer_label,
    load_causal_arc_local,
    load_clevrer_local,
    load_esc50_local,
)
from benchmarks.common.reporting import assert_disjoint_ids, format_markdown_table  # noqa: E402
from benchmarks.common.splits import wav_energy_summary  # noqa: E402
from benchmarks.run_external_suite import run_suite  # noqa: E402
from benchmarks.run_text_causal import _is_cladder_ood, _load_cladder_local, _load_corr2cause_local  # noqa: E402


def _write_wav(path: Path, seed_i: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        samples = [int(8000 * (((k + seed_i) % 7) - 3) / 3) for k in range(96)]
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def _seed_local_datasets(root: Path) -> None:
    (root / "cladder").mkdir(parents=True)
    cl_rows = [
        {"story_id": None if i == 0 else f"s{i}", "prompt": f"cause {i % 3} effect {i}",
         "label": "yes" if i % 2 == 0 else "no", "sensical": "anticommonsense" if i >= 22 else "commonsense",
         "rung": None if i == 0 else 2}
        for i in range(28)
    ]
    (root / "cladder" / "cladder-v1-q-balanced.json").write_text(json.dumps(cl_rows), encoding="utf-8")

    (root / "corr2cause").mkdir(parents=True)
    specs = (("dev.csv", 12, "d"), ("test.csv", 14, "t"), ("perturbation_by_refactorization_dev.csv", 6, "d"),
             ("perturbation_by_refactorization_test.csv", 6, "p"))
    for fname, n, pref in specs:
        with (root / "corr2cause" / fname).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["id", "input", "label"])
            w.writeheader()
            for i in range(n):
                w.writerow({"id": f"{pref}{i}", "input": f"graph {pref} node {i}", "label": str(i % 2)})

    (root / "causal_arc").mkdir(parents=True)
    lines = [
        json.dumps({"model_id": f"m{i // 4:02d}", "features": [float(i % 5), float((i * 3) % 7), 1.0],
                    "label": float((i % 5) * 0.4 - 0.5)})
        for i in range(40)
    ]
    (root / "causal_arc" / "causal_arc.jsonl").write_text("\n".join(lines), encoding="utf-8")

    (root / "clevrer").mkdir(parents=True)
    for fname, rng in (("part_a.json", range(12)), ("part_b.json", range(12, 24))):
        chunk = [
            {"scene_index": i, "questions": [
                {"question_type": "descriptive", "question": f"b{i}", "answer": "yes" if i % 2 == 0 else "no"},
                {"question_type": "descriptive", "question": f"open{i}", "answer": "metal"},
                {"question_type": "counterfactual", "question": f"cf{i}", "choices": [
                    {"choice": "c_ok", "answer": "correct"}, {"choice": "c_bad", "answer": "wrong"},
                ]},
            ]}
            for i in rng
        ]
        (root / "clevrer" / fname).write_text(json.dumps(chunk), encoding="utf-8")

    (root / "esc50").mkdir(parents=True)
    with (root / "esc50" / "esc50.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["filename", "fold", "target", "category"])
        w.writeheader()
        for i in range(36):
            fold = 1 + (i % 3) if i < 16 else (4 if i < 28 else 5)
            fname = f"{fold}-{i}.wav"
            _write_wav(root / "esc50" / "audio" / fname, i)
            w.writerow({"filename": fname, "fold": str(fold), "target": str(i % 2), "category": f"c{i % 4}"})


def test_all_five_local_parsers_distinct_ood_and_live_arm_c(tmp_path: Path) -> None:
    """All 5 real local parsers produce disjoint train/test IDs, distinct OOD splits & live Arm C."""
    _seed_local_datasets(tmp_path)
    loaders = [
        ("cladder", _load_cladder_local(tmp_path / "cladder", shots=4)),
        ("corr2cause", _load_corr2cause_local(tmp_path / "corr2cause", shots=4)),
        ("causal_arc", load_causal_arc_local(tmp_path / "causal_arc", shots=4)),
        ("clevrer", load_clevrer_local(tmp_path / "clevrer", shots=4)),
        ("esc50", load_esc50_local(tmp_path / "esc50", shots=4)),
    ]
    for name, sp in loaders:
        assert sp is not None, f"Parser returned None for {name}"
        assert_disjoint_ids(sp.train_ids, sp.test_ids)
        assert sp.ood_x.shape[0] >= 2 and sp.test_x.shape[0] >= 2
        if sp.ood_x.shape == sp.test_x.shape:
            assert not torch.equal(sp.ood_x, sp.test_x), f"{name} OOD duplicated test_x!"
    summaries = run_suite(
        ["cladder", "corr2cause", "causal_arc", "clevrer", "esc50"],
        seeds=(9001,), shots=4, device="cpu", dry_run=False, data_root=tmp_path,
    )
    assert all(s.status == "OK" and s.arms["causal_sheaf"]["base_sha256_ok"] for s in summaries)
    assert all(float(s.arms["causal_sheaf"]["anchor_drift_mean"]) < 1e-4 for s in summaries)
    assert all(int(s.arms["causal_sheaf"]["rolled_back_total"]) == 0 for s in summaries)
    assert loaders[0][1] is not None
    arms = evaluate_three_arms(loaders[0][1], seed=9001, shots=4, device="cpu", metric_name="accuracy")
    assert arms["causal_sheaf"].anchor_drift < 1e-4 and arms["causal_sheaf"].base_sha256_ok


def test_clevrer_polarity_corr2cause_dev_exclusion_and_esc50_wav_guards(tmp_path: Path) -> None:
    """Pin CLEVRER label polarity, Corr2Cause OOD dev-exclusion/real IDs & ESC-50 WAV-only guards."""
    _seed_local_datasets(tmp_path)
    assert _clevrer_label("correct") == 1.0 and _clevrer_label("wrong") == 0.0
    assert _clevrer_label(None) is None and _clevrer_label("metal") is None
    sp_clev = load_clevrer_local(tmp_path / "clevrer", shots=4)
    assert sp_clev is not None and sp_clev.ood_y.tolist()[:2] == [[1.0], [0.0]]
    assert len(sp_clev.train_ids) + len(sp_clev.test_ids) == 24
    sp_c2c = _load_corr2cause_local(tmp_path / "corr2cause", shots=4)
    assert sp_c2c is not None and all(i.startswith("p") for i in sp_c2c.test_ids[-6:])
    no_wav = tmp_path / "esc50_csv_only"
    no_wav.mkdir()
    (no_wav / "esc50.csv").write_text((tmp_path / "esc50" / "esc50.csv").read_text(encoding="utf-8"))
    assert load_esc50_local(no_wav, shots=4) is None and wav_energy_summary(no_wav) is None
    assert _is_cladder_ood({"rung": None}) is False and _is_cladder_ood({"rung": "bad"}) is False


def test_missing_data_fail_closed_and_dry_run_metadata_polish(tmp_path: Path) -> None:
    """dry_run=True never fabricates adapter_dir; dry_run=False missing data returns MISSING_DATA."""
    with pytest.raises(ValueError, match="leakage"):
        assert_disjoint_ids(["d0", "d1"], ["d1", "t0"])
    dry = run_suite(["cladder"], seeds=(9001,), shots=4, device="cpu", dry_run=True,
                    model_name="mock-llm", out_adapter_dir=str(tmp_path / "never_written"))
    assert dry[0].adapter_dir is None and "mock-llm" in format_markdown_table(dry)
    miss = run_suite(["esc50"], seeds=(9001,), shots=4, device="cpu", dry_run=False, data_root=tmp_path / "empty")
    assert miss[0].status == "MISSING_DATA" and "MISSING_DATA" in format_markdown_table(miss)
