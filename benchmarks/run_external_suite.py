"""Unified 4/4-modality external public benchmark runner (Text, Photo/2D, Video, Audio).

Usage:
    uv run python benchmarks/run_external_suite.py --dry-run
    uv run python benchmarks/run_external_suite.py --benchmarks cladder,corr2cause,clevrer --shots 8
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common.backbone import LoadedBackbone, encode_texts_with_backbone, load_and_attach_backbone  # noqa: E402
from benchmarks.common.reporting import BenchmarkSummary, format_markdown_table, write_json_report  # noqa: E402
from benchmarks.run_text_causal import run_cladder, run_corr2cause  # noqa: E402
from benchmarks.run_vision_audio_causal import run_causal_arc, run_clevrer, run_esc50  # noqa: E402

_RUNNERS: dict[str, Callable[..., BenchmarkSummary]] = {
    "cladder": run_cladder,
    "corr2cause": run_corr2cause,
    "causal_arc": run_causal_arc,
    "clevrer": run_clevrer,
    "esc50": run_esc50,
}


def _resolve_device(req: str) -> str:
    if req != "auto":
        return req
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def run_suite(
    benchmarks: list[str],
    seeds: tuple[int, ...] = (9001, 9002, 9003),
    shots: int = 8,
    device: str = "cpu",
    dry_run: bool = True,
    out_json: str | None = None,
    model_name: str = "none",
    base_model_dir: str | None = None,
    out_adapter_dir: str | None = None,
    data_root: Path | None = None,
    max_samples: int | None = None,
) -> list[BenchmarkSummary]:
    """Execute selected benchmarks across all seeds with optional live HF backbone encoding."""
    backbone: LoadedBackbone | None = None
    saved_dir: str | None = None
    text_enc: Callable[[list[str]], torch.Tensor] | None = None
    if not dry_run and (base_model_dir is not None or model_name != "none"):
        backbone = load_and_attach_backbone(model_name, base_model_dir, out_adapter_dir, device)
        saved_dir = backbone.adapter_dir
        bb = backbone
        text_enc = lambda ts: encode_texts_with_backbone(bb, ts)  # noqa: E731
    label = base_model_dir if (model_name == "none" and base_model_dir is not None) else model_name
    summaries: list[BenchmarkSummary] = []
    try:
        for name in benchmarks:
            key = name.strip().lower()
            if key not in _RUNNERS:
                raise KeyError(f"Unknown benchmark '{key}'. Valid: {sorted(_RUNNERS)}")
            kwargs: dict[str, object] = {
                "seeds": seeds, "shots": shots, "device": device, "dry_run": dry_run,
                "text_encoder": text_enc, "max_samples": max_samples,
            }
            if data_root is not None:
                kwargs["data_root"] = data_root
            raw = _RUNNERS[key](**kwargs)
            summaries.append(replace(raw, model_name=label, adapter_dir=saved_dir))
    finally:
        if backbone is not None:
            backbone.handle.detach()
    if out_json is not None:
        write_json_report(summaries, out_json)
    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 4/4-modality causal public benchmark suite.")
    parser.add_argument("--benchmarks", default="cladder,corr2cause,causal_arc,clevrer,esc50")
    parser.add_argument("--model", default="none", help="Optional HF backbone ID (or 'none' for feature mode).")
    parser.add_argument("--base-model-dir", default=None, help="Read-only local base model directory.")
    parser.add_argument("--out-adapter-dir", default=None, help="Output dir for CausalSheaf sidecar adapter.")
    parser.add_argument("--data-root", default=None, help="Optional override dir for local benchmark datasets.")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap samples per split for fast live runs.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--shots", type=int, default=8)
    parser.add_argument("--seeds", default="9001,9002,9003")
    parser.add_argument("--dry-run", action="store_true", help="Use deterministic offline fixtures.")
    parser.add_argument("--out-json", default=None, help="Optional JSON output report path.")
    args = parser.parse_args(argv)

    benches = [b for b in args.benchmarks.split(",") if b.strip()]
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    dev = _resolve_device(args.device)
    summaries = run_suite(
        benches, seeds=seeds, shots=args.shots, device=dev, dry_run=args.dry_run, out_json=args.out_json,
        model_name=args.model, base_model_dir=args.base_model_dir, out_adapter_dir=args.out_adapter_dir,
        data_root=Path(args.data_root) if args.data_root else None, max_samples=args.max_samples,
    )
    shown_adapter = summaries[0].adapter_dir if summaries else None
    print(
        f"# 4/4-Modality Causal Benchmark Suite (device={dev}, shots={args.shots}, "
        f"dry_run={args.dry_run}, model={args.model}, adapter_dir={shown_adapter})"
    )
    print(format_markdown_table(summaries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
