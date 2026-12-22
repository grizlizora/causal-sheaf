"""Credential-isolated, fail-closed NDIF (nnsight >= 0.8.4) single-trace layer-pair client."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import os
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from benchmarks.common.ndif_pooling import _LAYER_PATHS, NDIFTransitionResult, resolve_layers, trace_prompt_chunks

PREFERRED_NDIF_MODELS: tuple[str, ...] = (
    "Qwen/Qwen2.5-72B-Instruct", "Qwen/Qwen3-14B", "allenai/Olmo-3.1-32B-Instruct",
    "google/gemma-2-9b-it", "Qwen/Qwen2.5-7B-Instruct",
)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SECRETS = Path.home() / ".config" / "causal-wm" / "secrets.env"
_PLACEHOLDERS = frozenset({"", "PENDING", "CHANGEME", "YOUR_KEY_HERE", "YOUR_NDIF_KEY_HERE", "NONE", "NULL"})
_resolve_layers = resolve_layers
__all__ = [
    "NDIFTransitionResult", "PREFERRED_NDIF_MODELS", "_LAYER_PATHS", "_REPO_ROOT",
    "fetch_ndif_layer_pairs", "list_ndif_running_models", "load_ndif_api_key",
    "scrub_secret", "select_best_ndif_model",
]


def scrub_secret(text: str, secret: str | None) -> str:
    """Redact API secret (raw and stripped) from any error or diagnostic message."""
    if not secret:
        return text
    out, s = text.replace(secret, "[REDACTED]"), secret.strip()
    return out.replace(s, "[REDACTED]") if s else out


def load_ndif_api_key(secrets_path: Path | None = None) -> str | None:
    """Load NDIF_API_KEY from env or external secrets file (rejects any repo-internal path)."""
    path = _DEFAULT_SECRETS if secrets_path is None else Path(secrets_path)
    if path.resolve().is_relative_to(_REPO_ROOT.resolve()):
        raise ValueError(f"Refusing repo-internal secrets_path: {path}")
    env_val = os.environ.get("NDIF_API_KEY")
    if env_val is not None and env_val.strip().upper() not in _PLACEHOLDERS:
        return env_val.strip()
    if not path.is_file():
        return None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            val = v.strip().strip('"').strip("'").strip()
            if k.strip() == "NDIF_API_KEY" and val.upper() not in _PLACEHOLDERS:
                return val
    return None


def list_ndif_running_models(
    status_url: str = "https://api.ndif.us/status",
    status_fetcher: Callable[[str], Any] | None = None, timeout: float = 15.0,
) -> list[str]:
    """Query NDIF status (dict or list deployments) and return sorted RUNNING model IDs."""
    if status_fetcher is not None:
        payload = status_fetcher(status_url)
    else:
        with urllib.request.urlopen(status_url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    deps = payload.get("deployments", {}) if isinstance(payload, dict) else payload
    entries = list(deps.items()) if isinstance(deps, dict) else [(None, x) for x in (deps or [])]
    return sorted({
        str(item.get("repo_id") or item.get("model_id") or item.get("name") or key)
        for key, item in entries
        if isinstance(item, dict) and str(item.get("application_state", "")).upper() == "RUNNING"
        and (item.get("repo_id") or item.get("model_id") or item.get("name") or key)
    })


def select_best_ndif_model(
    running_models: list[str] | None = None, status_fetcher: Callable[[str], Any] | None = None
) -> str:
    """Select highest-priority RUNNING NDIF model from PREFERRED_NDIF_MODELS."""
    running = list_ndif_running_models(status_fetcher=status_fetcher) if running_models is None else running_models
    fallback = running[0] if running else PREFERRED_NDIF_MODELS[0]
    return next((c for c in PREFERRED_NDIF_MODELS if c in running), fallback)


def fetch_ndif_layer_pairs(
    prompts: list[str], model_id: str = "auto", layer_index: int = -2, pooling: str = "last",
    secrets_path: Path | None = None, status_fetcher: Callable[[str], Any] | None = None,
    batch_size: int = 16,
) -> NDIFTransitionResult:
    """Extract per-prompt (h_l, h_{l+1}) residual states via chunked OOM-safe NDIF traces."""
    api_key, has_ns = load_ndif_api_key(secrets_path), importlib.util.find_spec("nnsight") is not None
    if api_key is None or not has_ns:
        avail = list_ndif_running_models(status_fetcher=status_fetcher) if status_fetcher is not None else None
        msg = "Missing NDIF_API_KEY" if api_key is None else "Optional extra 'nnsight>=0.8.4' not installed"
        return NDIFTransitionResult(
            "pending_credentials", model_id, None, None, None, api_key is not None, has_ns, msg, avail
        )
    with contextlib.redirect_stdout(sys.stderr):
        ns = importlib.import_module("nnsight")
        ns.CONFIG.API.APIKEY, ns.CONFIG.APP.REMOTE_LOGGING = api_key, False
        try:
            avail = list_ndif_running_models(status_fetcher=status_fetcher) if model_id == "auto" else None
            resolved = select_best_ndif_model(avail) if model_id == "auto" else model_id
            ctor = getattr(ns, "TransformersModel", None)
            lm = ctor(resolved, task="text-generation") if callable(ctor) else ns.LanguageModel(resolved)
            layers = resolve_layers(lm)
            if len(layers) < 2:
                raise ValueError(f"Model {resolved} exposes fewer than 2 layers.")
            eff = max(0, min(len(layers) - 2, len(layers) + layer_index if layer_index < 0 else layer_index))
            h_l, h_n = trace_prompt_chunks(ns, lm, layers, eff, prompts, pooling, batch_size=batch_size)
        except Exception as exc:
            raise RuntimeError(scrub_secret(str(exc), api_key)) from None
    return NDIFTransitionResult("ok", resolved, (eff, eff + 1), h_l, h_n, True, True, "ok", avail)
