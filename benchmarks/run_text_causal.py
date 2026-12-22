"""Text Causal Benchmarks: CLADDER (MIT) & Corr2Cause (MIT) with real local parsers & OOD splits."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from benchmarks.common.adapters import evaluate_three_arms
from benchmarks.common.reporting import BenchmarkSummary, missing_data_summary, summarize_seeds
from benchmarks.common.splits import build_dry_shift_split
from benchmarks.common.text_loaders import (
    is_cladder_ood as _is_cladder_ood,
)
from benchmarks.common.text_loaders import (
    load_cladder_local as _load_cladder_local,
)
from benchmarks.common.text_loaders import (
    load_corr2cause_local as _load_corr2cause_local,
)

__all__ = ["_is_cladder_ood", "_load_cladder_local", "_load_corr2cause_local", "run_cladder", "run_corr2cause"]

TextEncoder = Callable[[list[str]], torch.Tensor]
_DATA_ROOT = Path(__file__).resolve().parent / "data"
_CLADDER_HINT = "Place CLADDER JSON/CSV in benchmarks/data/cladder/ (causal-nlp/CLadder on HF)."
_C2C_HINT = "Place Corr2Cause dev.csv & test.csv in benchmarks/data/corr2cause/ (causal-nlp/corr2cause)."


def run_cladder(
    seeds: tuple[int, ...] = (9001, 9002, 9003), shots: int = 8, device: str = "cpu",
    dry_run: bool = True, data_root: Path = _DATA_ROOT,
    text_encoder: TextEncoder | None = None, max_samples: int | None = None,
) -> BenchmarkSummary:
    local = None if dry_run else _load_cladder_local(
        data_root / "cladder", shots, text_encoder=text_encoder, max_samples=max_samples
    )
    if not dry_run and local is None:
        return missing_data_summary("cladder", "Text", "accuracy", seeds, _CLADDER_HINT)
    per_seed, last_sp = [], None
    for s in seeds:
        last_sp = local if local is not None else build_dry_shift_split("cladder", s, shots)
        per_seed.append(evaluate_three_arms(last_sp, seed=s, shots=shots, device=device, metric_name="accuracy"))
    assert last_sp is not None
    return summarize_seeds(
        "cladder", "Text", "accuracy", seeds, per_seed, len(last_sp.train_x), len(last_sp.test_x)
    )


def run_corr2cause(
    seeds: tuple[int, ...] = (9001, 9002, 9003), shots: int = 8, device: str = "cpu",
    dry_run: bool = True, data_root: Path = _DATA_ROOT,
    text_encoder: TextEncoder | None = None, max_samples: int | None = None,
) -> BenchmarkSummary:
    local = None if dry_run else _load_corr2cause_local(
        data_root / "corr2cause", shots, text_encoder=text_encoder, max_samples=max_samples
    )
    if not dry_run and local is None:
        return missing_data_summary("corr2cause", "Text", "f1", seeds, _C2C_HINT)
    per_seed, last_sp = [], None
    for s in seeds:
        last_sp = local if local is not None else build_dry_shift_split("corr2cause", s + 101, shots)
        per_seed.append(evaluate_three_arms(last_sp, seed=s, shots=shots, device=device, metric_name="f1"))
    assert last_sp is not None
    return summarize_seeds(
        "corr2cause", "Text", "f1", seeds, per_seed, len(last_sp.train_x), len(last_sp.test_x)
    )
