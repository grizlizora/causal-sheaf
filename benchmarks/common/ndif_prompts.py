"""External public prompt loaders (cais/mmlu + causal-nlp/corr2cause) & micro CI splits for NDIF."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from benchmarks.common.reporting import assert_disjoint_ids

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
_CACHE_NAME = "ndif_external_cache.json"


def _fetch_hf_rows(
    dataset: str, config: str, split: str, length: int, fetcher: Callable[[str], Any] | None = None
) -> list[dict[str, Any]]:
    params = {"dataset": dataset, "config": config, "split": split, "offset": 0, "length": length}
    url = f"{_HF_ROWS_URL}?{urllib.parse.urlencode(params)}"
    if fetcher is not None:
        payload = fetcher(url)
    else:
        with urllib.request.urlopen(url, timeout=20.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    return [item["row"] for item in payload.get("rows", []) if isinstance(item, dict) and "row" in item]


def _fmt_mmlu(row: dict[str, Any]) -> str:
    choices = " | ".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(row.get("choices", [])))
    return f"Question: {row.get('question', '')}\nChoices: {choices}\nAnswer:"


def _fmt_corr2cause(row: dict[str, Any]) -> str:
    txt = str(row.get("input") or f"{row.get('premise', '')} Hypothesis: {row.get('hypothesis', '')}")
    return f"Causal Reasoning:\n{txt}\nDoes the hypothesis follow causally? Answer:"


def _load_external_raw(
    cache_dir: Path, offline: bool, fetcher: Callable[[str], Any] | None
) -> dict[str, list[dict[str, Any]]] | None:
    cache_path = cache_dir / _CACHE_NAME
    if fetcher is None and cache_path.is_file():
        data: dict[str, list[dict[str, Any]]] = json.loads(cache_path.read_text(encoding="utf-8"))
        return data
    if offline and fetcher is None:
        return None
    raw = {
        "mmlu_cs": _fetch_hf_rows("cais/mmlu", "high_school_computer_science", "test", 14, fetcher),
        "mmlu_math": _fetch_hf_rows("cais/mmlu", "high_school_mathematics", "test", 13, fetcher),
        "corr2cause": _fetch_hf_rows("causal-nlp/corr2cause", "default", "test", 16, fetcher),
    }
    if len(raw["mmlu_cs"]) < 14 or len(raw["mmlu_math"]) < 13 or len(raw["corr2cause"]) < 16:
        return None
    if fetcher is None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return raw


_Split = list[tuple[str, str]]


def _micro_splits() -> tuple[_Split, _Split, _Split, _Split]:
    anc = [
        (f"micro_anc_{i}", f"Domain anchor #{i}: compute ({i + 2} * 3 + 1) mod 7 in CS/Math.")
        for i in range(18)
    ]
    ho = [
        (f"micro_ho_{i}", f"Held-out anchor #{i}: binary length of integer {20 + i * 3}.")
        for i in range(9)
    ]
    sup = [
        (f"micro_sup_{i}", f"Causal DAG #{i}: X -> Z -> Y, under do(Z={i % 2}) does X affect Y?")
        for i in range(8)
    ]
    test = [
        (f"micro_te_{i}", f"Causal DAG #{i}: U -> X, U -> Y, X -> Y; under do(X={i % 2}) isolate effect.")
        for i in range(8)
    ]
    return anc, ho, sup, test


def build_ndif_prompt_splits(
    dataset: str = "external", cache_dir: Path | None = None, offline: bool = False,
    fetcher: Callable[[str], Any] | None = None,
) -> tuple[list[str], dict[str, slice], dict[str, Any]] | None:
    """Build strictly disjoint (anc=18, ho=9, sup=8, test=8) prompt splits; None if offline & uncached."""
    if dataset not in ("external", "micro"):
        raise ValueError(f"Unknown dataset '{dataset}'; expected 'external' or 'micro'.")
    cdir = (_REPO_ROOT / "benchmarks" / "data") if cache_dir is None else Path(cache_dir)
    if dataset == "micro":
        anc_p, ho_p, sup_p, te_p = _micro_splits()
        meta: dict[str, Any] = {"dataset": "micro", "sources": ["synthetic_ci_micro"]}
    else:
        raw = _load_external_raw(cdir, offline=offline, fetcher=fetcher)
        if raw is None:
            return None
        cs = [(f"mmlu_cs_{i}", _fmt_mmlu(r)) for i, r in enumerate(raw["mmlu_cs"][:14])]
        ma = [(f"mmlu_math_{i}", _fmt_mmlu(r)) for i, r in enumerate(raw["mmlu_math"][:13])]
        c2c = [(f"corr2cause_{i}", _fmt_corr2cause(r)) for i, r in enumerate(raw["corr2cause"][:16])]
        anc_p, ho_p = cs[:9] + ma[:9], cs[9:14] + ma[9:13]
        sup_p, te_p = c2c[:8], c2c[8:16]
        meta = {
            "dataset": "external",
            "sources": [
                "cais/mmlu:high_school_computer_science",
                "cais/mmlu:high_school_mathematics",
                "causal-nlp/corr2cause",
            ],
        }
    all_pairs = anc_p + ho_p + sup_p + te_p
    anc_ids, ho_ids = [p[0] for p in anc_p], [p[0] for p in ho_p]
    sup_ids, te_ids = [p[0] for p in sup_p], [p[0] for p in te_p]
    assert_disjoint_ids(anc_ids, ho_ids)
    assert_disjoint_ids(sup_ids, te_ids)
    assert_disjoint_ids(anc_ids + ho_ids, sup_ids + te_ids)
    slices = {
        "anc": slice(0, len(anc_p)),
        "ho": slice(len(anc_p), len(anc_p) + len(ho_p)),
        "sup": slice(len(anc_p) + len(ho_p), len(anc_p) + len(ho_p) + len(sup_p)),
        "test": slice(len(anc_p) + len(ho_p) + len(sup_p), len(all_pairs)),
    }
    meta["counts"] = {k: int(v.stop - v.start) for k, v in slices.items()}
    return [p[1] for p in all_pairs], slices, meta
