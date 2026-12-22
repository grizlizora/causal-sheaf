"""Deterministic 3-seed Before-vs-After reporting & zero-overlap ID leakage guard."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArmMetrics:
    """Single-seed evaluation result for one benchmark arm."""

    arm_name: str
    metric_name: str
    score: float
    ood_score: float
    anchor_drift: float
    rolled_back: int
    base_sha256_ok: bool


@dataclass(frozen=True)
class BenchmarkSummary:
    """Aggregated 3-seed mean +/- std summary for a public causal benchmark."""

    benchmark: str
    modality: str
    metric_name: str
    seeds: tuple[int, ...]
    arms: dict[str, dict[str, float | bool]]
    train_count: int
    test_count: int
    status: str = "OK"
    model_name: str = "none"
    adapter_dir: str | None = None
    hint: str = ""


def assert_disjoint_ids(train_ids: Iterable[str], test_ids: Iterable[str]) -> None:
    """Fail loudly if ANY story_id / graph_id / model_id leaks between train and test splits."""
    overlap = set(train_ids).intersection(test_ids)
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(f"Zero-overlap ID leakage violation ({len(overlap)} shared IDs): {sample}")


def _mean_std(vals: list[float]) -> tuple[float, float]:
    n = max(len(vals), 1)
    m = sum(vals) / float(n)
    return m, math.sqrt(sum((v - m) ** 2 for v in vals) / float(n))


def missing_data_summary(
    benchmark: str, modality: str, metric_name: str, seeds: tuple[int, ...], hint: str
) -> BenchmarkSummary:
    """Fail-closed summary when dry_run=False and local dataset files are absent."""
    print(f"[{benchmark}] MISSING_DATA: {hint}")
    return BenchmarkSummary(
        benchmark, modality, metric_name, seeds, {}, 0, 0, status="MISSING_DATA", hint=hint
    )


def summarize_seeds(
    benchmark: str, modality: str, metric_name: str, seeds: tuple[int, ...],
    per_seed_arms: list[dict[str, ArmMetrics]], train_count: int, test_count: int,
) -> BenchmarkSummary:
    """Aggregate per-seed 3-arm results into deterministic mean +/- std summary."""
    arms_out: dict[str, dict[str, float | bool]] = {}
    for arm in per_seed_arms[0]:
        rows = [s[arm] for s in per_seed_arms]
        sc_m, sc_s = _mean_std([r.score for r in rows])
        ood_m, ood_s = _mean_std([r.ood_score for r in rows])
        dr_m, dr_s = _mean_std([r.anchor_drift for r in rows])
        arms_out[arm] = {
            "score_mean": sc_m, "score_std": sc_s,
            "ood_mean": ood_m, "ood_std": ood_s,
            "anchor_drift_mean": dr_m, "anchor_drift_std": dr_s,
            "rolled_back_total": float(sum(r.rolled_back for r in rows)),
            "base_sha256_ok": all(r.base_sha256_ok for r in rows),
        }
    return BenchmarkSummary(benchmark, modality, metric_name, seeds, arms_out, train_count, test_count)


def format_markdown_table(summaries: list[BenchmarkSummary]) -> str:
    """Render concise Before-vs-After Markdown table with OOD scores, rollbacks & model metadata."""
    header = (
        "| Benchmark | Modality | Metric | Arm A: Base (gate=0) | Arm B: Flat MLP "
        "| Arm C: CausalSheaf | Arm C OOD | Arm B Drift | Arm C Drift | Rollbacks | SHA-256 |"
    )
    lines: list[str] = []
    if summaries and (summaries[0].model_name != "none" or summaries[0].adapter_dir is not None):
        lines.append(f"_Model: `{summaries[0].model_name}` | Adapter: `{summaries[0].adapter_dir}`_")
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    lines.extend([header, sep])
    for s in summaries:
        if s.status != "OK" or "causal_sheaf" not in s.arms:
            lines.append(
                f"| `{s.benchmark}` | {s.modality} | {s.metric_name} "
                "| MISSING_DATA | MISSING_DATA | MISSING_DATA | MISSING_DATA | - | - | - | - |"
            )
            continue
        a, b, c = s.arms["base"], s.arms["flat_mlp"], s.arms["causal_sheaf"]
        rb = int(c["rolled_back_total"])
        lines.append(
            f"| `{s.benchmark}` | {s.modality} | {s.metric_name} "
            f"| {a['score_mean']:.3f} ± {a['score_std']:.3f} "
            f"| {b['score_mean']:.3f} ± {b['score_std']:.3f} "
            f"| **{c['score_mean']:.3f} ± {c['score_std']:.3f}** "
            f"| {c['ood_mean']:.3f} ± {c['ood_std']:.3f} "
            f"| {b['anchor_drift_mean']:.2e} "
            f"| **{c['anchor_drift_mean']:.2e}** "
            f"| {rb} | {'OK' if c['base_sha256_ok'] else 'FAIL'} |"
        )
    return "\n".join(lines)


def write_json_report(summaries: list[BenchmarkSummary], out_path: str | Path) -> Path:
    """Persist structured 3-seed benchmark report as UTF-8 JSON."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([asdict(s) for s in summaries], indent=2), encoding="utf-8")
    return p
