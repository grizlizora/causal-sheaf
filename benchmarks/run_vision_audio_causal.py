"""Photo/2D (CausalARC JSONL/JSON), Video (CLEVRER JSON) & Audio (ESC-50) runners (0 GPL)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from benchmarks.common.adapters import evaluate_three_arms
from benchmarks.common.media_loaders import load_causal_arc_local, load_clevrer_local, load_esc50_local
from benchmarks.common.reporting import BenchmarkSummary, missing_data_summary, summarize_seeds
from benchmarks.common.splits import build_dry_shift_split

TextEncoder = Callable[[list[str]], torch.Tensor]
_DATA_ROOT = Path(__file__).resolve().parent / "data"
_ARC_HINT = "Place CausalARC JSONL or nested static 2D-grid JSON in benchmarks/data/causal_arc/ (zero GPL)."
_CLEVRER_HINT = "Place CLEVRER question/annotation JSONs in benchmarks/data/clevrer/ (MIT CSAIL)."
_ESC50_HINT = "Place ESC-50 esc50.csv AND audio/*.wav in benchmarks/data/esc50/ (WAV audio required)."


def run_causal_arc(
    seeds: tuple[int, ...] = (9001, 9002, 9003), shots: int = 5, device: str = "cpu",
    dry_run: bool = True, data_root: Path = _DATA_ROOT,
    text_encoder: TextEncoder | None = None, max_samples: int | None = None,
) -> BenchmarkSummary:
    del text_encoder
    local = None if dry_run else load_causal_arc_local(data_root / "causal_arc", shots, max_samples=max_samples)
    if not dry_run and local is None:
        return missing_data_summary("causal_arc", "Photo/2D", "neg_mse", seeds, _ARC_HINT)
    per_seed, last_sp = [], None
    for s in seeds:
        last_sp = (
            local if local is not None else build_dry_shift_split("causal_arc", s + 201, shots, 24, "regression")
        )
        per_seed.append(evaluate_three_arms(last_sp, seed=s, shots=shots, device=device, metric_name="neg_mse"))
    assert last_sp is not None
    return summarize_seeds(
        "causal_arc", "Photo/2D", "neg_mse", seeds, per_seed, len(last_sp.train_x), len(last_sp.test_x)
    )


def run_clevrer(
    seeds: tuple[int, ...] = (9001, 9002, 9003), shots: int = 8, device: str = "cpu",
    dry_run: bool = True, data_root: Path = _DATA_ROOT,
    text_encoder: TextEncoder | None = None, max_samples: int | None = None,
) -> BenchmarkSummary:
    local = None if dry_run else load_clevrer_local(
        data_root / "clevrer", shots, text_encoder=text_encoder, max_samples=max_samples
    )
    if not dry_run and local is None:
        return missing_data_summary("clevrer", "Video", "accuracy", seeds, _CLEVRER_HINT)
    per_seed, last_sp = [], None
    for s in seeds:
        last_sp = local if local is not None else build_dry_shift_split("clevrer", s + 301, shots, 24, "binary")
        per_seed.append(evaluate_three_arms(last_sp, seed=s, shots=shots, device=device, metric_name="accuracy"))
    assert last_sp is not None
    return summarize_seeds(
        "clevrer", "Video", "accuracy", seeds, per_seed, len(last_sp.train_x), len(last_sp.test_x)
    )


def run_esc50(
    seeds: tuple[int, ...] = (9001, 9002, 9003), shots: int = 8, device: str = "cpu",
    dry_run: bool = True, data_root: Path = _DATA_ROOT,
    text_encoder: TextEncoder | None = None, max_samples: int | None = None,
) -> BenchmarkSummary:
    del text_encoder
    local = None if dry_run else load_esc50_local(data_root / "esc50", shots, max_samples=max_samples)
    if not dry_run and local is None:
        return missing_data_summary("esc50", "Audio", "accuracy", seeds, _ESC50_HINT)
    per_seed, last_sp = [], None
    for s in seeds:
        last_sp = local if local is not None else build_dry_shift_split("esc50", s + 401, shots, 24, "binary")
        per_seed.append(evaluate_three_arms(last_sp, seed=s, shots=shots, device=device, metric_name="accuracy"))
    assert last_sp is not None
    return summarize_seeds(
        "esc50", "Audio", "accuracy", seeds, per_seed, len(last_sp.train_x), len(last_sp.test_x)
    )
