"""Structural candidate mechanism generators: trap thresholds, action deltas, DPO/LGG."""

from __future__ import annotations

import itertools
import math

import numpy as np

from causal_wm.contracts import EpisodeBatch, HypothesisSpec


def propose_trap_candidates(batch: EpisodeBatch) -> list[HypothesisSpec]:
    """Induce route/offload/horizon/reward & monotone+band trap hypotheses purely from support."""
    fails = [t for t in batch.support if t.next_state.trap_triggered]
    safes = [t for t in batch.support if not t.next_state.trap_triggered]
    if not fails or not safes:
        return []
    non_y = [i for i in range(batch.n_slots) if i != batch.target_slot]
    def _dx_mean(i: int) -> float:
        return float(np.mean([t.next_state.features[i] - t.state.features[i] for t in fails]))

    pos_slot = max(non_y, key=_dx_mean)
    rem = [i for i in non_y if i != pos_slot]
    route_slot = max(
        rem, key=lambda i: sum(1 for t in safes if t.state.features[i] == 0.0 and t.next_state.features[i] > 0.0)
    )
    r_trap = float(np.median([t.state.features[route_slot] for t in fails]))
    p_trap = float(np.median([t.next_state.features[pos_slot] for t in fails]))
    short_safes = [t for t in safes if abs(t.next_state.features[route_slot] - r_trap) < 0.5]
    det_trs = [t for t in safes if abs(t.next_state.features[route_slot] - r_trap) >= 0.5]
    rem_load = [i for i in rem if i != route_slot]
    if not short_safes or not rem_load:
        return []
    load_slot = max(
        rem_load,
        key=lambda i: min(t.state.features[i] for t in fails) - max(t.state.features[i] for t in short_safes),
    )
    lo = max(t.state.features[load_slot] for t in short_safes)
    hi = min(t.state.features[load_slot] for t in fails)
    hi_max = max(t.state.features[load_slot] for t in fails)
    if hi <= lo:
        return []
    det_e = [t for t in det_trs if t.state.features[route_slot] == 0.0]
    det_g = [t for t in det_trs if t.next_state.goal_reached]
    det_m = [t for t in det_trs if not t.next_state.goal_reached and t.state.features[route_slot] != 0.0]
    sh_g = [t for t in short_safes if t.next_state.goal_reached]
    sh_s = [t for t in short_safes if not t.next_state.goal_reached]
    offload = float(np.median([t.next_state.features[load_slot] for t in det_e])) if det_e else lo
    r_ss = float(np.median([t.reward for t in sh_s])) if sh_s else 0.0
    r_sg = float(np.median([t.reward for t in sh_g])) if sh_g else r_ss
    h_sh = float(np.median([t.next_state.features[pos_slot] for t in sh_g])) if sh_g else p_trap + 1.0
    r_de = float(np.median([t.reward for t in det_e])) if det_e else 0.0
    r_ds = float(np.median([t.reward for t in det_m])) if det_m else 0.0
    r_dg = float(np.median([t.reward for t in det_g])) if det_g else r_de
    dg_pos = [t.next_state.features[pos_slot] for t in det_g]
    h_dt = float(np.median(dg_pos)) if dg_pos else float(batch.max_horizon)
    shared = (offload, r_ss, r_sg, h_sh, r_de, r_ds, r_dg, h_dt, float(np.median([t.reward for t in fails])))
    base_code, tau_mid = 2.0 * math.log(batch.n_slots + 1), 0.5 * (lo + hi)
    return [
        HypothesisSpec(
            "trap_mono", "trap_threshold", (route_slot, pos_slot, load_slot), batch.target_slot,
            (r_trap, p_trap, tau_mid, hi_max, 0.0) + shared, 0.0, base_code, metadata=(("free_params", 1.0),),
        ),
        HypothesisSpec(
            "trap_band", "trap_threshold", (route_slot, pos_slot, load_slot), batch.target_slot,
            (r_trap, p_trap, tau_mid, hi_max + 0.1 * (hi_max - lo), 1.0) + shared, 0.0,
            base_code, metadata=(("free_params", 3.0),),
        ),
    ]


def propose_delta_candidates(batch: EpisodeBatch) -> list[HypothesisSpec]:
    """Induce action-delta actuator mechanism when actions directly increment distinct slots."""
    acted = {t.action.target_slot for t in batch.support if t.action.target_slot != batch.target_slot}
    if len(acted) < 2 or any(t.next_state.trap_triggered for t in batch.support):
        return []
    sup = batch.support
    ds = [abs(t.next_state.features[t.action.target_slot] - t.state.features[t.action.target_slot]) for t in sup]
    if float(np.mean(ds)) < 0.1:
        return []
    w, c = [0.0] * batch.n_slots, [0.0] * batch.n_slots
    for s in acted:
        trs = [t for t in batch.support if t.action.target_slot == s and abs(t.action.value) > 1e-6]
        if not trs:
            continue
        w[s] = float(np.median([(t.next_state.features[s] - t.state.features[s]) / t.action.value for t in trs]))
        ratios = [
            (t.next_state.features[batch.target_slot] - t.state.features[batch.target_slot])
            / (t.next_state.features[s] - t.state.features[s])
            for t in trs if abs(t.next_state.features[s] - t.state.features[s]) > 1e-5
        ]
        c[s] = float(np.median(ratios)) if ratios else 0.0
    return [HypothesisSpec(
        "delta_actuator_base", "delta_actuator", tuple(sorted(acted)), batch.target_slot,
        tuple(w + c), 0.0, len(acted) * math.log(batch.n_slots + 1),
        metadata=(("free_params", float(2 * len(acted))),),
    )]


def propose_conjunctive_candidates(batch: EpisodeBatch) -> list[HypothesisSpec]:
    """DPO/LGG induction for binary targets: single-parent (decoy) + 2-parent conjunctions."""
    ys = [t.next_state.features[batch.target_slot] for t in batch.support]
    if any(t.next_state.trap_triggered for t in batch.support):
        return []
    if not all(abs(y) < 1e-6 or abs(y - 1.0) < 1e-6 for y in ys):
        return []
    pos = [t.state.features for t in batch.support if t.next_state.features[batch.target_slot] >= 0.5]
    neg = [t.state.features for t in batch.support if t.next_state.features[batch.target_slot] < 0.5]
    if not pos or not neg:
        return []
    non_y, hyps, exact_ind = [i for i in range(batch.n_slots) if i != batch.target_slot], [], set()
    for i in non_y:
        lo, hi = max(f[i] for f in neg), min(f[i] for f in pos)
        if hi <= lo:
            continue
        if (lo - min(f[i] for f in neg)) < 1e-6 and (max(f[i] for f in pos) - hi) < 1e-6:
            exact_ind.add(i)
        hyps.append(HypothesisSpec(
            f"single_{i}", "single_threshold", (i,), batch.target_slot, (0.5 * (lo + hi),),
            0.0, math.log(batch.n_slots + 1), metadata=(("free_params", 1.0),),
        ))
    for i, j in itertools.combinations(non_y, 2):
        if i in exact_ind or j in exact_ind:
            continue
        p_i, p_j = min(f[i] for f in pos), min(f[j] for f in pos)
        n_i, n_j = [f[i] for f in neg if f[i] < p_i], [f[j] for f in neg if f[j] < p_j]
        ti = 0.5 * (p_i + max(n_i)) if n_i else 0.5 * p_i
        tj = 0.5 * (p_j + max(n_j)) if n_j else 0.5 * p_j
        if all(f[i] > ti and f[j] > tj for f in pos) and all(not (f[i] > ti and f[j] > tj) for f in neg):
            hyps.append(HypothesisSpec(
                f"conj_{i}_{j}", "conjunctive_gate", (i, j), batch.target_slot, (ti, tj),
                0.0, 2.0 * math.log(batch.n_slots + 1), metadata=(("free_params", 2.0),),
            ))
    return hyps
