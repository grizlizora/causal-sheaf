# `VERIFY.md` — ~60-Second Skeptic's Verification Protocol (`causal-wm v0.1.1`)

Every claim in `README.md` and `docs/BENCHMARKS.md` is reproducible offline or on a standard CPU laptop in ~60 seconds (warm cache) with pure `numpy + torch` (plus `sympy` in dev deps). No GPU, no API keys, no hidden offsets (`zero_posthoc_offset = true`).

## 1. Environment & Dependency Purity Check (~2 s)

```bash
uv sync --dev
python3 -c "import tomllib, pathlib; d = tomllib.loads(pathlib.Path('pyproject.toml').read_text())['project']['dependencies']; print(d); assert len(d) == 2"
```

Expected: core runtime dependencies are strictly `numpy` and `torch` (zero `sklearn`, zero GPL packages).

## 2. Static Gates: Lint, Strict Typing & File Line Budgets (~4 s)

```bash
uv run ruff check .
uv run mypy src tests benchmarks
python3 -c "
from pathlib import Path
bad = [(str(p), len(p.read_text().splitlines()), lim)
       for r, lim in [('src', 135), ('benchmarks', 135), ('tests', 150)]
       for p in sorted(Path(r).rglob('*.py')) if len(p.read_text().splitlines()) > lim]
assert not bad, bad
print('Line budgets OK')
"
```

Expected: `0` ruff errors, `0` mypy errors, `Line budgets OK`.

## 3. Full Test Suite: 7 SymPy Certificates + 100-Case Fuzz + Anti-Gaming Oracles (~35 s)

```bash
uv run pytest -v
```

Includes:
- **7 Formal SymPy Certificates + Negative Mutants:**
  - `tests/test_formal_invariants.py` (2D PGA unit motor & rigid sandwich, skew-symmetric causal bivector, Pearl `do(X_k)` surgery, Wald SPRT & 15/30 Escrow monotonicity).
  - `tests/test_formal_regime_nullspace.py` (`ImmuneRegimeGate` $C^2$ quintic smoothstep $\alpha(u) = 10u^3 - 15u^4 + 6u^5$ + production binding; Right-Nullspace Zero-Drift Theorem $P_\perp = I - V^\top V$; Cayley orthogonal & time-reversible bivector transport $C(B) = (I - \frac{1}{2}B)^{-1}(I + \frac{1}{2}B)$ vs Euler mutant).
- **100-Case Property & Fuzz + Chaos/Conformal Suites:** `tests/test_property_fuzz.py` (50 random DAG `do_surgery` cases + 50 `CausalSheafLayer` edge cases), `tests/test_chaos_and_ux.py` (adaptive coreset growth, `fp16`/`bf16` zero-drift, 2D `[B,D]` forward, `no_grad()`), and `tests/test_conformal_and_tikhonov.py` (full-rank Tikhonov rescue, scale-free Conformal ACI, HT `mse_optimal_e_clip`, NIS Joseph variance).
- **Anti-Gaming & Neural Oracles:** `CAUSAL-GAUNTLET-5` (K=5 & K=8), `bf16` + portable checkpoints + tamper rejection, 128-slot routing, latent confounder synthesis (`0/50` FP), and frozen Transformer cycle-loss ablation.

## 4. Real External CPU Proof (`Asia`, `Sachs`, `UCI Optical Split-Digits`, ~8–15 s)

```bash
uv run python benchmarks/run_cpu_external_proof.py --device cpu
```

- First run caches real public `Sachs` (`Science 2005`, 11 proteins) and `UCI Optical Digits` (`optdigits.tes`, 1,797 8×8 handwritten digits) into `.gitignored` `benchmarks/data/`.
- Verify fail-closed honesty with an empty cache (`--offline` NEVER substitutes synthetic data):

```bash
uv run python -c "
from pathlib import Path; import tempfile
from benchmarks.run_cpu_external_proof import run_external_cpu_proof
with tempfile.TemporaryDirectory() as d:
    r = run_external_cpu_proof(device='cpu', offline=True, cache_dir=Path(d))
    assert r['zero_posthoc_offset'] is True and r['sachs']['status'] == 'MISSING_DATA' and r['uci_split_digits']['status'] == 'MISSING_DATA'
    print('Offline fail-closed OK:', r['asia']['status'], r['sachs']['status'], r['uci_split_digits']['status'])
"
```

## 5. Parameter-Matched Phase-1 Co-Training + Phase-2 Few-Shot Transformer (~15 s on CPU)

```bash
uv run python benchmarks/run_cotrain_transformer.py --device cpu --shots 8 --seeds 9001,9002,9003
```

Deterministic CPU pass criteria: `params_sheaf (169,541) <= params_vanilla (176,449)`, `Anchor Drift <= 1e-4` (exact `0.00e+00` vs `3.21e-01` for `vanilla_flat_adapter`), `Base SHA-256 = OK`, and `Arm C Pre -> Post: Test 0.430 -> 0.505 | OOD 0.430 -> 0.523` (matching `docs/BENCHMARKS.md` Section 3).

## 6. Optional Remote NDIF 7B–72B LLM Proof (`cais/mmlu` + `causal-nlp/corr2cause`, zero local GPU)

```bash
uv sync --dev --extra ndif
NDIF_API_KEY="YOUR_NDIF_KEY" uv run python benchmarks/run_ndif_llm_proof.py --model auto --dataset external
```

- Core `[project].dependencies` stays strictly `numpy + torch` (`nnsight>=0.8.4` is isolated in optional `[ndif]`).
- Without `NDIF_API_KEY` or `nnsight`, `run_ndif_llm_proof.py` fails closed with `status=pending_credentials` (and `--offline` without cached `cais/mmlu` + `causal-nlp/corr2cause` emits `status=MISSING_DATA`), making CI 100% offline (`tests/test_ndif_llm_proof.py`).
