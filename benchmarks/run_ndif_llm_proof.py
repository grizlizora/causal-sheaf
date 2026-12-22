"""Remote NDIF (nnsight >= 0.8.4) 14B-72B LLM residual-stream proof (zero local GPU)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common.ndif_client import fetch_ndif_layer_pairs  # noqa: E402
from benchmarks.common.ndif_eval import evaluate_ndif_transitions  # noqa: E402
from benchmarks.common.ndif_prompts import build_ndif_prompt_splits  # noqa: E402

__all__ = ["evaluate_ndif_transitions", "format_ndif_markdown", "main", "run_ndif_llm_proof"]


def run_ndif_llm_proof(
    model_id: str = "auto", dataset: str = "external", layer_index: int = -2, pooling: str = "last",
    offline: bool = False, cache_dir: Path | None = None, secrets_path: Path | None = None,
    out_json: str | None = None, seeds: tuple[int, ...] = (9001, 9002, 9003, 9004, 9005),
    status_fetcher: Callable[[str], Any] | None = None, prompt_fetcher: Callable[[str], Any] | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run credential-isolated, zero-leakage 4-arm NDIF proof; fail-closed on missing cache/creds."""
    t0 = time.perf_counter()
    built = build_ndif_prompt_splits(dataset=dataset, cache_dir=cache_dir, offline=offline, fetcher=prompt_fetcher)
    if built is None:
        rep: dict[str, Any] = {
            "status": "MISSING_DATA", "dataset": dataset, "zero_posthoc_offset": True,
            "detail": "External prompt cache missing under --offline (never substituting synthetic prompts).",
            "wall_time_s": round(time.perf_counter() - t0, 2),
        }
        _maybe_write_json(rep, out_json)
        return rep
    prompts, slices, source_meta = built
    tr = fetch_ndif_layer_pairs(
        prompts, model_id=model_id, layer_index=layer_index, pooling=pooling,
        secrets_path=secrets_path, status_fetcher=status_fetcher, batch_size=batch_size,
    )
    if tr.status != "ok" or tr.h_l is None or tr.h_next is None:
        rep = {
            "status": tr.status, "dataset": dataset, "zero_posthoc_offset": True,
            "source_meta": source_meta, "ndif": tr.to_dict(),
            "wall_time_s": round(time.perf_counter() - t0, 2),
        }
        _maybe_write_json(rep, out_json)
        return rep
    ev = evaluate_ndif_transitions(tr.h_l, tr.h_next, slices, seeds=seeds)
    rep = {
        "status": "ok", "dataset": dataset, "zero_posthoc_offset": True, "source_meta": source_meta,
        "ndif": tr.to_dict(), "eval": ev, "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    _maybe_write_json(rep, out_json)
    return rep


def _maybe_write_json(rep: dict[str, Any], out_json: str | None) -> None:
    if out_json is not None:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2), encoding="utf-8")


def _fmt_ms(pair: tuple[float, float], prec: int = 4) -> str:
    return f"`{pair[0]:.{prec}f} ± {pair[1]:.{prec}f}`"


def format_ndif_markdown(rep: dict[str, Any]) -> str:
    """Format honest Markdown summary table for NDIF 4-arm residual-stream proof."""
    st = rep["status"]
    if st != "ok":
        detail = rep.get("detail") or rep.get("ndif", {}).get("detail", st)
        return f"# Remote NDIF LLM Proof (`status={st}`, `dataset={rep.get('dataset')}`)\n- {detail}"
    nd, ev = rep["ndif"], rep["eval"]
    lines = [
        f"# Remote NDIF LLM Proof (`{nd['model_id']}`, layers `{nd['layer_pair']}`, "
        f"`D={ev['d_full']}`, `d_proj={ev['d_proj']}`, `{rep['wall_time_s']}s`)",
        f"- Dataset: `{rep['dataset']}` | `zero_posthoc_offset={rep['zero_posthoc_offset']}` "
        f"| Native-`D` drift: `{ev['native_d_anchor_drift']:.2e}` "
        f"| Native rolled_back: `{ev.get('native_d_rolled_back', False)}` "
        f"| Native SHA-256: `{'OK' if ev['native_d_sha256_ok'] else 'FAIL'}`",
        "",
        "| Arm | Novel MSE (`N=8`) | Residual Cos | Held-Out Pres MSE (`N=9`) "
        "| Held-Out Drift | Cal Anchor Drift (`N=18`) | SHA-256 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm, d in ev["arms"].items():
        lines.append(
            f"| `{arm}` | {_fmt_ms(d['novel_mse'])} | {_fmt_ms(d['novel_cos'], 3)} | {_fmt_ms(d['ho_pres_mse'])} "
            f"| `{d['ho_drift'][0]:.2e}` | `{d['anchor_drift'][0]:.2e}` "
            f"| `{'OK' if d['sha256_ok'] else 'FAIL'}` |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run remote NDIF (nnsight>=0.8.4) 4-arm LLM proof.")
    p.add_argument("--model", default="auto")
    p.add_argument("--dataset", default="external", choices=("external", "micro"))
    p.add_argument("--layer", type=int, default=-2)
    p.add_argument("--pooling", default="last", choices=("last", "mean"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--out-json", default=None)
    args = p.parse_args(argv)
    rep = run_ndif_llm_proof(
        model_id=args.model, dataset=args.dataset, layer_index=args.layer,
        pooling=args.pooling, offline=args.offline, out_json=args.out_json, batch_size=args.batch_size,
    )
    print(format_ndif_markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
