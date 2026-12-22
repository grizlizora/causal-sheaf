"""Cross-platform Phase-1 Co-Training + Phase-2 Few-Shot Transformer benchmark (0 downloads)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common.cotrain_arch import CoTrainArmResult, build_matched_models  # noqa: E402
from benchmarks.common.cotrain_data import generate_cotrain_dataset  # noqa: E402
from benchmarks.common.cotrain_model import phase1_cotrain, run_phase2_arms  # noqa: E402


@dataclass(frozen=True)
class CoTrainSummary:
    device: str
    seeds: tuple[int, ...]
    shots: int
    steps: int
    wall_time_s: float
    arms: dict[str, dict[str, float | int | bool]]
    params_vanilla: int
    params_sheaf: int
    train_ids_count: int
    test_ids_count: int


def _resolve_device(req: str) -> str:
    if req != "auto":
        return req
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def _mean_std(vals: list[float]) -> tuple[float, float]:
    n = max(len(vals), 1)
    m = sum(vals) / float(n)
    return m, math.sqrt(sum((v - m) ** 2 for v in vals) / float(n))


def run_cotrain_benchmark(
    seeds: tuple[int, ...] = (9001, 9002, 9003), shots: int = 8, steps: int = 200,
    device: str = "cpu", fast: bool = False, out_json: str | None = None,
) -> CoTrainSummary:
    """Run parameter-matched 3-arm Phase-1 Co-Training + Phase-2 K-shot benchmark across seeds."""
    t0, eff_steps, dev = time.perf_counter(), (20 if fast else steps), torch.device(_resolve_device(device))
    per_seed: list[dict[str, CoTrainArmResult]] = []
    p_van, p_sheaf, n_tr, n_te = 0, 0, 0, 0
    for seed in seeds:
        data = generate_cotrain_dataset(seed=seed, shots=shots)
        n_tr, n_te = len(data.train_ids), len(data.test_ids)
        van_m, sheaf_m, handle, p_van, p_sheaf = build_matched_models(16, 64, dev, seed)
        assert p_van >= p_sheaf, f"Fairness violation: params_vanilla={p_van} < params_sheaf={p_sheaf}"
        phase1_cotrain(van_m, sheaf_m, handle, data, steps=eff_steps, batch_size=32, seed=seed, device=dev)
        per_seed.append(run_phase2_arms(van_m, sheaf_m, handle, data, p_van, p_sheaf, dev, seed))
    arms_out: dict[str, dict[str, float | int | bool]] = {}
    for arm in ("vanilla_base", "vanilla_flat_adapter", "causal_sheaf_cotrained"):
        rows = [r[arm] for r in per_seed]
        te_m, te_s = _mean_std([r.test_acc for r in rows])
        oo_m, oo_s = _mean_std([r.ood_acc for r in rows])
        an_m, an_s = _mean_std([r.anchor_acc for r in rows])
        dr_m, dr_s = _mean_std([r.anchor_drift for r in rows])
        arms_out[arm] = {
            "params": rows[0].params, "test_acc_mean": te_m, "test_acc_std": te_s,
            "ood_acc_mean": oo_m, "ood_acc_std": oo_s, "anchor_acc_mean": an_m, "anchor_acc_std": an_s,
            "anchor_drift_mean": dr_m, "anchor_drift_std": dr_s,
            "base_sha256_ok": all(r.base_sha256_ok for r in rows),
        }
        if rows[0].pre_test_acc is not None and rows[0].pre_ood_acc is not None:
            pt_m, pt_s = _mean_std([float(r.pre_test_acc or 0.0) for r in rows])
            po_m, po_s = _mean_std([float(r.pre_ood_acc or 0.0) for r in rows])
            arms_out[arm].update(pre_test_mean=pt_m, pre_test_std=pt_s, pre_ood_mean=po_m, pre_ood_std=po_s)
    summary = CoTrainSummary(
        str(dev), seeds, shots, eff_steps, time.perf_counter() - t0, arms_out, p_van, p_sheaf, n_tr, n_te
    )
    if out_json is not None:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return summary


def format_cotrain_table(s: CoTrainSummary) -> str:
    """Format concise Markdown table for the 3-arm co-trained Transformer benchmark."""
    lines = [
        f"# Phase-1 Co-Train + Phase-2 K={s.shots} ({s.device}, steps={s.steps}, {s.wall_time_s:.1f}s)",
        "| Arm | Params | Test Acc | OOD Acc (Flipped) | Anchor Acc | Anchor Drift | SHA-256 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm, d in s.arms.items():
        lines.append(
            f"| `{arm}` | {int(d['params']):,} "
            f"| {d['test_acc_mean']:.3f} ± {d['test_acc_std']:.3f} "
            f"| {d['ood_acc_mean']:.3f} ± {d['ood_acc_std']:.3f} "
            f"| {d['anchor_acc_mean']:.3f} ± {d['anchor_acc_std']:.3f} "
            f"| {d['anchor_drift_mean']:.2e} | {'OK' if d['base_sha256_ok'] else 'FAIL'} |"
        )
    c = s.arms.get("causal_sheaf_cotrained", {})
    if "pre_test_mean" in c:
        lines.append(
            f"Arm C Pre -> Post: Test {c['pre_test_mean']:.3f} -> {c['test_acc_mean']:.3f} | "
            f"OOD {c['pre_ood_mean']:.3f} -> {c['ood_acc_mean']:.3f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase-1 Co-Training + Phase-2 Few-Shot Transformer benchmark.")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--seeds", default="9001,9002,9003")
    p.add_argument("--shots", type=int, default=8)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--fast", action="store_true", help="Quick 20-step CI smoke mode.")
    p.add_argument("--out-json", default=None)
    args = p.parse_args(argv)
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    res = run_cotrain_benchmark(seeds, args.shots, args.steps, args.device, args.fast, args.out_json)
    print(format_cotrain_table(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
