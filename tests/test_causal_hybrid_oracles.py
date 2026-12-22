"""Golden Oracles GS-1..GS-5, Multi-Seed K=5 Stability & Honest Ablations (GS-4)."""

from __future__ import annotations

import time

import pytest

from causal_wm import WORLDS
from causal_wm.agent import CausalSheafAgent
from causal_wm.worlds import evaluate_world

_EVAL_SEED = 9001
_EPISODES = 20


def test_causal_sheaf_core_passes_gs1_gs2_gs3_k8_all_five_worlds() -> None:
    """GS-1/2/3/5: CAUSAL-SHEAF-CORE (K=8 shots, P<=2) >= 85% JPR on all 5 worlds < 10s."""
    t0 = time.perf_counter()
    for name in WORLDS.names():
        world = WORLDS.create(name)
        m = evaluate_world(
            world,
            agent_factory=CausalSheafAgent,
            master_seed=_EVAL_SEED,
            n_episodes=_EPISODES,
            support_shots=8,
        )
        assert m.mean_shots == 8.0
        assert m.mean_probes <= 2.0
        assert m.jpr >= 0.85, (
            f"GS-1/2/3 FAILED on {world.name} (K=8): JPR={m.jpr:.3f} "
            f"(CF={m.cf_accuracy:.3f}, Plan={m.plan_success:.3f}, Trap={m.trap_rate:.3f})"
        )
    assert (time.perf_counter() - t0) < 10.0


@pytest.mark.parametrize("seed", [9001, 4201, 1337])
def test_multiseed_k5_stability_all_five_worlds(seed: int) -> None:
    """Multi-seed K=5 gate: >= 85% JPR on every world across 3 independent seeds."""
    for name in WORLDS.names():
        m = evaluate_world(
            WORLDS.create(name),
            agent_factory=CausalSheafAgent,
            master_seed=seed,
            n_episodes=16,
            support_shots=5,
        )
        assert m.jpr >= 0.85, (
            f"Multi-seed K=5 FAILED on {name} seed={seed}: JPR={m.jpr:.3f} "
            f"(CF={m.cf_accuracy:.3f}, Plan={m.plan_success:.3f})"
        )


def test_gs4_ablation_active_efe_required_for_confounded_and_markov() -> None:
    """GS-4 Ablation: disabling active_efe sharply drops JPR on ConfoundedForge & MarkovEquivMaze."""
    for name in ("confounded_forge", "markov_equiv_maze"):
        world = WORLDS.create(name)
        full = evaluate_world(world, CausalSheafAgent, _EVAL_SEED, _EPISODES, support_shots=8)
        abl = evaluate_world(
            world,
            lambda: CausalSheafAgent(use_active_efe=False),
            _EVAL_SEED,
            _EPISODES,
            support_shots=8,
        )
        assert full.jpr >= 0.85
        assert abl.jpr < 0.25, f"Ablation no_active_efe did not drop on {world.name}: {abl.jpr:.3f}"
        assert (full.jpr - abl.jpr) >= 0.60


def test_gs4_ablation_fail_barrier_honest_multistep_on_glass_bridge() -> None:
    """GS-4 Ablation: disabling Phi^fail/Escrow (with honest multi-step rollout) drops GlassBridge."""
    world = WORLDS.create("glass_bridge_trap")
    full = evaluate_world(world, CausalSheafAgent, _EVAL_SEED, _EPISODES, support_shots=8)
    abl = evaluate_world(
        world,
        lambda: CausalSheafAgent(use_fail_barrier=False),
        _EVAL_SEED,
        _EPISODES,
        support_shots=8,
    )
    assert full.jpr >= 0.85
    assert abl.jpr < 0.15, f"Honest multi-step ablation no_fail_barrier did not drop: {abl.jpr:.3f}"
    assert abl.trap_rate > 0.85


def test_gs4_ablation_treg_reinduction_required_for_fault_line_shift() -> None:
    """GS-4 Ablation: disabling T-reg Zero-False-Slashing sharply drops JPR on FaultLineShift."""
    world = WORLDS.create("fault_line_shift")
    full = evaluate_world(world, CausalSheafAgent, _EVAL_SEED, _EPISODES, support_shots=8)
    abl = evaluate_world(
        world,
        lambda: CausalSheafAgent(use_treg_reinduction=False),
        _EVAL_SEED,
        _EPISODES,
        support_shots=8,
    )
    assert full.jpr >= 0.85
    assert abl.jpr < 0.15, f"Ablation no_treg_reinduction did not drop: {abl.jpr:.3f}"


def test_gs5_exact_determinism_across_repeated_runs() -> None:
    """GS-5 & L5: Bit-for-bit identical JPR and metrics across repeated runs with fixed seed."""
    for name in WORLDS.names():
        m1 = evaluate_world(WORLDS.create(name), CausalSheafAgent, master_seed=777, n_episodes=6, support_shots=5)
        m2 = evaluate_world(WORLDS.create(name), CausalSheafAgent, master_seed=777, n_episodes=6, support_shots=5)
        assert m1.jpr == m2.jpr
        assert m1.cf_accuracy == m2.cf_accuracy
        assert m1.plan_success == m2.plan_success
        assert m1.mean_probes == m2.mean_probes
