"""Common 3-arm evaluation adapters and 3-seed Before-vs-After reporting helpers."""

from benchmarks.common.adapters import evaluate_three_arms
from benchmarks.common.reporting import (
    ArmMetrics,
    BenchmarkSummary,
    assert_disjoint_ids,
    format_markdown_table,
    summarize_seeds,
    write_json_report,
)
from benchmarks.common.splits import BenchmarkSplit

__all__ = [
    "ArmMetrics",
    "BenchmarkSplit",
    "BenchmarkSummary",
    "assert_disjoint_ids",
    "evaluate_three_arms",
    "format_markdown_table",
    "summarize_seeds",
    "write_json_report",
]
