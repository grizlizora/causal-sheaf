"""Single-command real external CPU proof: Asia (BNLearn), Sachs (Science 2005) & UCI Split-Digits."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common.external_cpu_data import load_sachs_real, load_uci_digits_real  # noqa: E402
from benchmarks.common.external_cpu_eval import eval_asia, eval_sachs  # noqa: E402
from benchmarks.common.uci_digits_eval import eval_uci_split_digits  # noqa: E402


def run_external_cpu_proof(
    device: str = "cpu", offline: bool = False, cache_dir: Path | None = None,
    shots: int = 8, out_json: str | None = None,
) -> dict[str, Any]:
    """Run all 3 real external benchmarks with zero_posthoc_offset=True and honest MISSING_DATA."""
    t0 = time.perf_counter()
    cdir = (_REPO_ROOT / "benchmarks" / "data") if cache_dir is None else cache_dir
    asia = eval_asia(seeds=(9001, 9002, 9003), shots=shots)
    sachs = eval_sachs(load_sachs_real(cdir, offline=offline), seeds=(9001, 9002, 9003), shots=shots)
    uci = eval_uci_split_digits(
        load_uci_digits_real(cdir, offline=offline),
        seeds=(9001, 9002, 9003, 9004, 9005), shots=shots, device=device,
    )
    report: dict[str, Any] = {
        "device": device, "offline": offline, "zero_posthoc_offset": True,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "asia": asia, "sachs": sachs, "uci_split_digits": uci,
    }
    if out_json is not None:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _fmt_ms(pair: tuple[float, float], prec: int = 4) -> str:
    return f"`{pair[0]:.{prec}f} ± {pair[1]:.{prec}f}`"


def format_external_proof_markdown(rep: dict[str, Any]) -> str:
    """Format honest raw Markdown tables (mean ± std) for all 3 external CPU benchmarks."""
    hdr = (
        f"# Real External CPU Proof (`device={rep['device']}`, "
        f"`zero_posthoc_offset={rep['zero_posthoc_offset']}`, `{rep['wall_time_s']}s`)"
    )
    a = rep["asia"]
    lines = [
        hdr, "", "## 1. Asia (Lauritzen & Spiegelhalter 1988, exact BNLearn CPTs, 3 seeds, K=8)",
        "| Method | Exact `P(Y \\| do(X))` MAE | Max Anchor Drift |", "| :--- | :---: | :---: |",
        f"| Observational `P(Y \\| X)` (K=0) | `{a['obs_mae_mean']:.4f} ± {a['obs_mae_std']:.4f}` | `0.00e+00` |",
        f"| Empirical Mean (K={a['shots']}) | `{a['emp_mae_mean']:.4f} ± {a['emp_mae_std']:.4f}` | `N/A` |",
        f"| `CausalSheafLayer` (K={a['shots']}) | `{a['sheaf_mae_mean']:.4f} ± {a['sheaf_mae_std']:.4f}` "
        f"| `{a['anchor_drift_max']:.2e}` |",
        "", "## 2. Sachs (Science 2005, 11 human immune proteins, 7 chemical do-regimes, 3 seeds)",
    ]
    s = rep["sachs"]
    if s["status"] != "OK":
        lines.append(f"- Status: `{s['status']}` (run without `--offline` to cache real Sachs CSV).")
    else:
        lines.extend([
            "| Method | Interventional MSE | Interventional R^2 | 17-Edge DAG F1 | Max Anchor Drift |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| Observational `OLS` (K=0) | {_fmt_ms(s['ols_mse'])} | {_fmt_ms(s['ols_r2'])} "
            f"| {_fmt_ms(s['corr_dag_f1'], 3)} | `0.00e+00` |",
            f"| `OLS` + K={s['shots']} Mean-Shift | {_fmt_ms(s['k8_mse'])} | {_fmt_ms(s['k8_r2'])} "
            f"| {_fmt_ms(s['k8_dag_f1'], 3)} | `{s['k8_anchor_drift_max']:.2e}` |",
            f"| `CausalSheafLayer` (K={s['shots']}) | {_fmt_ms(s['sheaf_mse'])} | {_fmt_ms(s['sheaf_r2'])} "
            f"| {_fmt_ms(s['int_dag_f1'], 3)} | `{s['anchor_drift_max']:.2e}` |",
        ])
    lines.extend(["", "## 3. UCI Optical Split-Digits (0..7 Anchors -> K=8/class Unseen 8..9, 5 seeds)"])
    u = rep["uci_split_digits"]
    if u["status"] != "OK":
        lines.append(f"- Status: `{u['status']}` (run without `--offline` to cache real UCI `optdigits.tes`).")
    else:
        lines.extend([
            "| Arm | New-Task Acc (8..9) | Held-Out Old Acc (0..7) | Anchor Drift | SHA-256 |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for arm, d in u["arms"].items():
            lines.append(
                f"| `{arm}` | {_fmt_ms(d['new_acc'], 3)} | {_fmt_ms(d['old_acc'], 3)} "
                f"| `{d['anchor_drift'][0]:.2e}` | `{'OK' if d['sha256_ok'] else 'FAIL'}` |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run real external CPU proof (Asia, Sachs, UCI Split-Digits).")
    p.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    p.add_argument("--offline", action="store_true", help="Do not download; emit honest MISSING_DATA if uncached.")
    p.add_argument("--shots", type=int, default=8)
    p.add_argument("--out-json", default=None)
    args = p.parse_args(argv)
    rep = run_external_cpu_proof(
        device=args.device, offline=args.offline, shots=args.shots, out_json=args.out_json
    )
    print(format_external_proof_markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
