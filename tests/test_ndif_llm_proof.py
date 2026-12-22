"""Offline mock CI tests for remote NDIF (nnsight>=0.8.4) client, OOM retry & 4-arm proof."""

from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from benchmarks.common import ndif_client as nc  # noqa: E402
from benchmarks.common.ndif_pooling import resolve_layers  # noqa: E402
from benchmarks.run_ndif_llm_proof import format_ndif_markdown, run_ndif_llm_proof  # noqa: E402


def test_ndif_model_discovery_and_priority() -> None:
    """Both dict & list deployment payloads filter STOPPED and respect priority order."""
    q72, q14, r, s = "Qwen/Qwen2.5-72B-Instruct", "Qwen/Qwen3-14B", "RUNNING", "STOPPED"
    dp = {"deployments": {
        "d1": {"repo_id": "google/gemma-2-9b-it", "application_state": r},
        "d2": {"repo_id": q72, "application_state": s}, "d3": {"repo_id": q14, "application_state": r},
    }}
    lp = {"deployments": [
        {"model_id": q72, "application_state": r}, {"model_id": q14, "application_state": r},
        {"model_id": "meta-llama/Dead", "application_state": s},
    ]}
    rd = nc.list_ndif_running_models(status_fetcher=lambda _: dp)
    rl = nc.list_ndif_running_models(status_fetcher=lambda _: lp)
    assert rd == [q14, "google/gemma-2-9b-it"] and nc.select_best_ndif_model(rd) == q14
    assert rl == [q72, q14] and nc.select_best_ndif_model(rl) == q72
    lm_g4 = types.SimpleNamespace(language_model=types.SimpleNamespace(layers=["L0", "L1"]))
    assert resolve_layers(types.SimpleNamespace(model=lm_g4)) == ["L0", "L1"]


def test_ndif_credential_isolation_and_scrubbing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject repo-internal secrets, enforce env>file precedence, fail-closed, scrub errors."""
    monkeypatch.delenv("NDIF_API_KEY", raising=False)
    ext = tmp_path / "secrets.env"
    ext.write_text("NDIF_API_KEY=PENDING\n", encoding="utf-8")
    rm = nc.fetch_ndif_layer_pairs(["hi"], secrets_path=ext)
    assert nc.load_ndif_api_key(ext) is None and rm.status == "pending_credentials" and not rm.has_credentials
    monkeypatch.setenv("NDIF_API_KEY", "env-key-123")
    with pytest.raises(ValueError, match="repo-internal"):
        nc.load_ndif_api_key(nc._REPO_ROOT / "secrets.env")
    ext.write_text('NDIF_API_KEY="file-key-456"\n', encoding="utf-8")
    assert nc.load_ndif_api_key(ext) == "env-key-123"
    monkeypatch.delenv("NDIF_API_KEY", raising=False)
    orig = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "nnsight" else orig(n, *a))
    r_no = nc.fetch_ndif_layer_pairs(["hi"], secrets_path=ext)
    assert nc.load_ndif_api_key(ext) == "file-key-456" and r_no.status == "pending_credentials"
    assert r_no.has_credentials and not r_no.nnsight_installed
    sc = nc.scrub_secret("err: file-key-456 failed", "file-key-456")
    assert "[REDACTED]" in sc and "file-key-456" not in sc


def _install_mock_nnsight(
    monkeypatch: pytest.MonkeyPatch, h_l_seq: torch.Tensor, h_n_seq: torch.Tensor,
    fail_msg: str | None = None, gemma4_layout: bool = False, oom_limit: int | None = None,
    pmap: list[str] | None = None,
) -> dict[str, Any]:
    st: dict[str, Any] = {"traces": 0, "invokes": 0, "invoke_active": False, "config_saved": False, "task": None}

    class _TM:
        def __init__(self, mid: str, task: str | None = None) -> None:
            st["task"], z = task, torch.zeros(1, h_l_seq.shape[1], h_l_seq.shape[2])
            self._lays = [types.SimpleNamespace(output=(z, None)) for _ in range(4)]
            inner = types.SimpleNamespace(layers=self._lays)
            self.model = types.SimpleNamespace(language_model=inner) if gemma4_layout else inner

        @contextmanager
        def trace(self, remote: bool = True) -> Any:
            assert remote is True
            st["traces"] += 1
            print("NOISY_NNSIGHT_BANNER")
            if fail_msg is not None: raise RuntimeError(fail_msg)  # noqa: E701
            cn = [0]

            @contextmanager
            def _inv(prompt: str) -> Any:
                cn[0] += 1
                if oom_limit is not None and cn[0] > oom_limit: raise RuntimeError("CUDA out of memory")  # noqa: E701
                i = pmap.index(prompt) if pmap is not None else st["invokes"] % len(h_l_seq)
                st["invokes"], st["invoke_active"] = st["invokes"] + 1, True
                self._lays[2].output, self._lays[3].output = (h_l_seq[i : i + 1], None), (h_n_seq[i : i + 1], None)
                try: yield None  # noqa: E701
                finally: st["invoke_active"] = False  # noqa: E701

            yield types.SimpleNamespace(invoke=_inv)

    def _save(obj: Any) -> Any:
        assert st["invoke_active"] is False, "ns.save() must run at tracer level"
        return types.SimpleNamespace(value=obj)

    cfg = types.SimpleNamespace(
        API=types.SimpleNamespace(APIKEY=None), APP=types.SimpleNamespace(REMOTE_LOGGING=True),
        save=lambda: st.__setitem__("config_saved", True),
    )
    mod, orig = types.ModuleType("nnsight"), importlib.util.find_spec
    mod.CONFIG, mod.TransformersModel, mod.save = cfg, _TM, _save  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nnsight", mod)
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: object() if n == "nnsight" else orig(n, *a))
    return st


def test_ndif_chunking_oom_retry_and_4arm_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify per-prompt invoke, tracer ns.save, OOM split-retry order, Gemma-4 & 4-arm proof."""
    torch.manual_seed(2301)
    n_tot, h_l_seq = 43, torch.randn(43, 4, 64)
    h_l_seq[27:] += 2.5
    h_n_seq = h_l_seq + 0.15 * torch.randn_like(h_l_seq)
    h_n_seq[27:] = h_l_seq[27:] + 0.6 * torch.roll(h_l_seq[27:], shifts=1, dims=-1)
    monkeypatch.setenv("NDIF_API_KEY", "super-secret-xyz")
    st_err = _install_mock_nnsight(monkeypatch, h_l_seq, h_n_seq, fail_msg="401 bad super-secret-xyz")
    with pytest.raises(RuntimeError) as ei:
        nc.fetch_ndif_layer_pairs(["a", "b"], model_id="Qwen/Qwen3-14B", batch_size=0)
    assert "super-secret-xyz" not in str(ei.value) and "[REDACTED]" in str(ei.value) and st_err["traces"] == 1
    var_p = ["longest_prompt_0000", "a", "mid_prompt_2", "b3"]
    st_oom = _install_mock_nnsight(monkeypatch, h_l_seq[:4], h_n_seq[:4], oom_limit=2, pmap=var_p)
    r_oom = nc.fetch_ndif_layer_pairs(var_p, model_id="google/gemma-4-26B-A4B-it", pooling="last", batch_size=4)
    assert r_oom.status == "ok" and st_oom["traces"] == 3 and r_oom.h_l is not None
    assert torch.allclose(r_oom.h_l, h_l_seq[:4, -1])
    prompts = [f"p{i:02d}" for i in range(n_tot)]
    st_l = _install_mock_nnsight(monkeypatch, h_l_seq, h_n_seq, gemma4_layout=True, pmap=prompts)
    capsys.readouterr()
    r_last = nc.fetch_ndif_layer_pairs(prompts, model_id="google/gemma-4-26B-A4B-it", pooling="last", batch_size=0)
    r_mean = nc.fetch_ndif_layer_pairs(prompts, model_id="Qwen/Qwen3-14B", pooling="mean", batch_size=0)
    assert capsys.readouterr().out == "" and st_l["traces"] == 2 and not st_l["config_saved"]
    assert r_last.h_l is not None and r_mean.h_l is not None and st_l["task"] == "text-generation"
    assert torch.allclose(r_last.h_l[0], h_l_seq[0, -1]) and torch.allclose(r_mean.h_l[0], h_l_seq[0].mean(0))
    assert run_ndif_llm_proof(dataset="external", offline=True, cache_dir=tmp_path)["status"] == "MISSING_DATA"
    st_run = _install_mock_nnsight(monkeypatch, h_l_seq, h_n_seq)
    rep = run_ndif_llm_proof(
        model_id="auto", dataset="micro", seeds=(9001, 9002), batch_size=16,
        status_fetcher=lambda _: {"deployments": [{"repo_id": "Qwen/Qwen3-14B", "application_state": "RUNNING"}]},
    )
    ev, cs, bf = rep["eval"], rep["eval"]["arms"]["causal_sheaf"], rep["eval"]["arms"]["base_frozen"]
    assert rep["status"] == "ok" and st_run["traces"] == 3 and st_run["invokes"] == n_tot
    assert bf["ho_pres_mse"][0] == 0.0 and cs["anchor_drift"][0] == 0.0 and cs["sha256_ok"]
    assert isinstance(ev["native_d_rolled_back"], bool) and "Held-Out Pres MSE" in format_ndif_markdown(rep)
