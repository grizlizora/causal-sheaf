"""Honest evaluators for Asia (BNLearn) & Sachs (Science 2005) with fair K=8 controls."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

import benchmarks.common.external_cpu_data as ecd
from causal_wm import CausalSheafLayer

ASIA_QUERIES: tuple[tuple[int, int, int], ...] = (
    (3, 6, 1), (5, 6, 1), (4, 7, 1), (2, 3, 1), (2, 4, 1), (5, 7, 1), (7, 2, 1), (6, 5, 1),
)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    n = max(len(vals), 1)
    m = sum(vals) / float(n)
    return m, math.sqrt(sum((v - m) ** 2 for v in vals) / float(n))


def eval_asia(seeds: tuple[int, ...] = (9001, 9002, 9003), shots: int = 8) -> dict[str, Any]:
    """Evaluate exact P(Y|do(X)) MAE: Obs (K=0), Empirical Mean (K=8) & CausalSheaf (K=8)."""
    obs_maes, emp_maes, sheaf_maes, max_drift = list[float](), list[float](), list[float](), 0.0
    for seed in seeds:
        obs, err_o, err_e, err_s = ecd.sample_asia(4000, seed=seed), [], [], []
        for q_idx, (tgt, do_n, do_v) in enumerate(ASIA_QUERIES):
            truth, mask = ecd.exact_asia_do_prob(tgt, do_n, do_v), obs[:, do_n] == float(do_v)
            err_o.append(abs((float(obs[mask, tgt].mean()) if mask.any() else float(obs[:, tgt].mean())) - truth))
            do_samp = ecd.sample_asia(shots, seed=seed + 100 + q_idx, do_node=do_n, do_val=do_v)
            err_e.append(abs(float(do_samp[:, tgt].mean()) - truth))
            torch.manual_seed(seed + q_idx * 17)
            layer = CausalSheafLayer(d_model=16, n_slots=4, d_slot=24, fast_rank=8, k_min=2, k_max=4)
            with torch.no_grad():
                layer.gate.fill_(1.0)
                layer.out_proj.bias.zero_()
            anc_t = torch.cat((torch.tensor(obs[:32], dtype=torch.float32), torch.zeros(32, 8)), dim=1)
            cue = torch.zeros(shots, 8)
            cue[:, do_n] = 1.0
            sup_x = torch.cat((torch.tensor(do_samp, dtype=torch.float32), cue), dim=1).unsqueeze(1)
            sup_in = sup_x.clone()
            sup_in[:, :, tgt] = 0.0
            layer.eval()
            st = layer.adapt_few_shot(sup_in, None, sup_x, anchor_h=anc_t.unsqueeze(1), steps=90, mode="hidden")
            max_drift = max(max_drift, float(st["anchor_drift"]))
            q_cue = torch.zeros(128, 8)
            q_cue[:, do_n] = 1.0
            q_in = torch.cat((torch.tensor(obs[32:160], dtype=torch.float32), q_cue), dim=1).unsqueeze(1)
            q_in[:, :, do_n], q_in[:, :, tgt] = float(do_v), 0.0
            with torch.no_grad():
                p_hat = float(layer(q_in, compute_losses=False).hidden_states[:, 0, tgt].clamp(0.0, 1.0).mean())
            err_s.append(abs(p_hat - truth))
        for dst, src in ((obs_maes, err_o), (emp_maes, err_e), (sheaf_maes, err_s)):
            dst.append(sum(src) / len(src))
    (om, os_), (em, es), (sm, ss) = _mean_std(obs_maes), _mean_std(emp_maes), _mean_std(sheaf_maes)
    return {
        "status": "OK", "nodes": len(ecd.ASIA_NODES), "queries": len(ASIA_QUERIES), "shots": shots,
        "obs_mae_mean": om, "obs_mae_std": os_, "emp_mae_mean": em, "emp_mae_std": es,
        "sheaf_mae_mean": sm, "sheaf_mae_std": ss, "anchor_drift_max": max_drift,
    }


def _dag_f1(mat: np.ndarray, true_edges: set[tuple[int, int]]) -> float:
    m = mat.copy()
    np.fill_diagonal(m, 0.0)
    flat = np.argsort(m.ravel())[::-1][:17]
    pred_e = {(int(k // 11), int(k % 11)) for k in flat if m.ravel()[k] > 0.0}
    return 2.0 * len(pred_e & true_edges) / max(len(pred_e) + len(true_edges), 1)


def eval_sachs(
    ds: ecd.SachsDataset | None, seeds: tuple[int, ...] = (9001, 9002, 9003), shots: int = 8
) -> dict[str, Any]:
    """Evaluate real Sachs (Science 2005): OLS (K=0), OLS+K=8 Mean-Shift & CausalSheaf (K=8)."""
    if ds is None:
        return {"status": "MISSING_DATA"}
    obs, w_ols = ds.obs_x, np.zeros((11, 11), dtype=np.float64)
    for j in range(11):
        ix = [k for k in range(11) if k != j]
        w_ols[ix, j] = np.linalg.solve(obs[:, ix].T @ obs[:, ix] + 1e-2 * np.eye(10), obs[:, ix].T @ obs[:, j])
    o_ms, sh_ms, k8_ms, o_r2 = list[float](), list[float](), list[float](), list[float]()
    sh_r2, k8_r2, dr_s, dr_k8 = list[float](), list[float](), list[float](), list[float]()
    cm, f1_c, f1_s, f1_k8 = {c: i for i, c in enumerate(ds.cols)}, list[float](), list[float](), list[float]()
    true_e = {(cm[u], cm[v]) for u, v in ds.edges}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        anc = torch.tensor(obs[rng.choice(len(obs), 48, replace=False)], dtype=torch.float32).unsqueeze(1)
        mo, ms, mk, ro, rs, rk, dsl, dkl = [], [], [], [], [], [], [], []
        sc_s, sc_k = np.zeros((11, 11)), np.zeros((11, 11))
        for r_idx, (_rn, (chunk, do_c)) in enumerate(ds.regimes.items()):
            perm = rng.permutation(len(chunk))
            sup_np, te_np = chunk[perm[:shots]], chunk[perm[shots : shots + 160]]
            pred_o, mc = te_np @ w_ols, [c for c in range(11) if c != do_c]
            var_y = max(float(np.var(te_np[:, mc])), 1e-6)
            mse_o = float(np.mean((pred_o[:, mc] - te_np[:, mc]) ** 2))
            mo.append(mse_o); ro.append(1.0 - mse_o / var_y)  # noqa: E702
            sh_k8 = (sup_np - sup_np @ w_ols).mean(axis=0)
            mse_k = float(np.mean(((pred_o + sh_k8)[:, mc] - te_np[:, mc]) ** 2))
            mk.append(mse_k); rk.append(1.0 - mse_k / var_y)  # noqa: E702
            dkl.append(float(np.abs(sh_k8).max()))
            sc_k[do_c] = np.maximum(sc_k[do_c], np.abs(sh_k8))
            torch.manual_seed(seed + r_idx * 31)
            layer = CausalSheafLayer(d_model=11, n_slots=4, d_slot=24, fast_rank=8, k_min=2, k_max=4)
            with torch.no_grad():
                layer.gate.fill_(1.0)
            layer.eval()
            sup_in = torch.tensor(sup_np @ w_ols, dtype=torch.float32).unsqueeze(1)
            sup_tg = torch.tensor(sup_np, dtype=torch.float32).unsqueeze(1)
            with torch.no_grad():
                pre_sup = layer(sup_in, compute_losses=False).hidden_states[:, 0]
            st = layer.adapt_few_shot(sup_in, None, sup_tg, anchor_h=anc, steps=80, mode="hidden")
            dsl.append(float(st["anchor_drift"]))
            with torch.no_grad():
                post_sup = layer(sup_in, compute_losses=False).hidden_states[:, 0]
                sc_s[do_c] = np.maximum(sc_s[do_c], (post_sup.mean(0) - pre_sup.mean(0)).abs().numpy())
                p_t = torch.tensor(pred_o, dtype=torch.float32).unsqueeze(1)
                p_s = layer(p_t, compute_losses=False).hidden_states[:, 0].numpy()
            mse_s = float(np.mean((p_s[:, mc] - te_np[:, mc]) ** 2))
            ms.append(mse_s); rs.append(1.0 - mse_s / var_y)  # noqa: E702
        for dst, src in ((o_ms, mo), (k8_ms, mk), (sh_ms, ms), (o_r2, ro), (k8_r2, rk), (sh_r2, rs)):
            dst.append(sum(src) / len(src))
        dr_s.append(max(dsl)); dr_k8.append(max(dkl))  # noqa: E702
        f1_c.append(_dag_f1(np.abs(np.corrcoef(obs, rowvar=False)), true_e))
        f1_k8.append(_dag_f1(sc_k, true_e)); f1_s.append(_dag_f1(sc_s, true_e))  # noqa: E702
    return {
        "status": "OK", "regimes": len(ds.regimes), "shots": shots,
        "ols_mse": _mean_std(o_ms), "k8_mse": _mean_std(k8_ms), "sheaf_mse": _mean_std(sh_ms),
        "ols_r2": _mean_std(o_r2), "k8_r2": _mean_std(k8_r2), "sheaf_r2": _mean_std(sh_r2),
        "anchor_drift_max": max(dr_s), "k8_anchor_drift_max": max(dr_k8),
        "corr_dag_f1": _mean_std(f1_c), "k8_dag_f1": _mean_std(f1_k8), "int_dag_f1": _mean_std(f1_s),
    }
