"""Strict zero-leakage Joint Pass Rate (JPR) evaluator for CAUSAL-GAUNTLET-5 (L4, GS-1..GS-5)."""

from __future__ import annotations

import time
from collections.abc import Callable

from causal_wm.contracts import Action, GauntletMetrics, Transition, WorldState
from causal_wm.worlds.base import AgentProtocol, CausalWorld


def evaluate_world(
    world: CausalWorld,
    agent_factory: Callable[[], AgentProtocol],
    master_seed: int,
    n_episodes: int,
    support_shots: int = 8,
) -> GauntletMetrics:
    """Evaluate an agent strictly: JPR=1 iff all do(X) counterfactuals pass AND goal with 0 traps."""
    if not (5 <= support_shots <= 10):
        raise ValueError(f"Few-shot budget requires K in [5, 10], got {support_shots}")
    t0 = time.perf_counter()
    jpr_hits = cf_hits = plan_hits = trap_hits = total_probes = total_shots = 0

    for ep in range(n_episodes):
        batch = world.generate_episode(master_seed, ep, support_shots)
        total_shots += len(batch.support)
        agent = agent_factory()
        probes_used = 0

        def _probe(st: WorldState, act: Action, budget: int = batch.probe_budget) -> Transition:
            nonlocal probes_used
            if probes_used >= budget:
                raise RuntimeError(f"Probe budget exceeded: {probes_used} >= {budget}")
            probes_used += 1
            return world.step(st, act)

        def _obs(n: int, eid: int = ep) -> tuple[Transition, ...]:
            return world.sample_observational(master_seed, eid, n)

        agent.fit(batch, _probe, _obs)
        total_probes += probes_used

        state = batch.eval_start
        trapped = state.trap_triggered
        for _ in range(batch.max_horizon):
            if state.goal_reached or trapped:
                break
            act = agent.act(state, world.available_actions(state))
            tr = world.step(state, act)
            agent.observe_online(tr)
            state = tr.next_state
            trapped = trapped or state.trap_triggered
            if tr.done:
                break

        plan_ok = state.goal_reached and not trapped
        cf_ok = all(
            abs(agent.predict_counterfactual(qs, iv) - world.counterfactual_ground_truth(qs, iv))
            < world.cf_tol
            for qs, iv in batch.cf_queries
        )
        cf_hits += int(cf_ok)
        plan_hits += int(plan_ok)
        trap_hits += int(trapped)
        jpr_hits += int(cf_ok and plan_ok)

    inv = 1.0 / max(n_episodes, 1)
    return GauntletMetrics(
        world_name=world.name,
        episodes=n_episodes,
        jpr=jpr_hits * inv,
        cf_accuracy=cf_hits * inv,
        plan_success=plan_hits * inv,
        trap_rate=trap_hits * inv,
        mean_shots=total_shots * inv,
        mean_probes=total_probes * inv,
        wall_seconds=time.perf_counter() - t0,
    )
