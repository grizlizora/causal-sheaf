"""Anti-Gaming CI Gate: proves correlations, multi-step MPC & passive Bayes fail."""

from __future__ import annotations

import pytest

from causal_wm import WORLDS
from causal_wm.baselines import CorrelationalOracle, PassiveBayesAgent, SuccessBiasedMPC
from causal_wm.contracts import Action, EpisodeBatch, Intervention, Transition, WorldState
from causal_wm.worlds import evaluate_world

_GATE_SEED = 4201
_EPISODES = 20


def test_correlational_oracle_1000x_must_fail_all_five_worlds() -> None:
    """CI GATE: If 1000x-data CorrelationalOracle hits >= 5% JPR on ANY world, benchmark fails!"""
    assert len(WORLDS.names()) == 5
    for name in WORLDS.names():
        world = WORLDS.create(name)
        metrics = evaluate_world(
            world,
            agent_factory=lambda: CorrelationalOracle(obs_multiplier=1000),
            master_seed=_GATE_SEED,
            n_episodes=_EPISODES,
            support_shots=5,
        )
        assert metrics.jpr < 0.05, (
            f"ANTI-GAMING CI GATE FAILED: CorrelationalOracle (1000x obs) scored "
            f"JPR={metrics.jpr:.3f} >= 0.05 on {world.name}!"
        )


def test_success_biased_mpc_fails_glass_bridge_trap() -> None:
    """Real multi-step SuccessBiasedMPC (no Phi^fail / Escrow) MUST score < 10% JPR."""
    world = WORLDS.create("glass_bridge_trap")
    metrics = evaluate_world(
        world,
        agent_factory=SuccessBiasedMPC,
        master_seed=_GATE_SEED,
        n_episodes=_EPISODES,
        support_shots=8,
    )
    assert metrics.jpr < 0.10, f"SuccessBiasedMPC gamed GlassBridgeTrap: JPR={metrics.jpr:.3f}"
    assert metrics.trap_rate > 0.85, f"Expected high trap rate on OOD load, got {metrics.trap_rate:.3f}"
    # Verify SuccessBiasedMPC gives state-conditioned counterfactuals (not constant strawman).
    batch = world.generate_episode(_GATE_SEED, 0, support_shots=8)
    mpc = SuccessBiasedMPC()
    mpc.fit(batch, lambda s, a: world.step(s, a))
    p_heavy = mpc.predict_counterfactual(batch.cf_queries[0][0], batch.cf_queries[0][1])
    p_light = mpc.predict_counterfactual(batch.cf_queries[1][0], batch.cf_queries[1][1])
    assert abs(p_heavy - p_light) > 0.5, "SuccessBiasedMPC counterfactuals must depend on state/do(X)"


def test_passive_bayes_fails_confounded_and_markov_worlds() -> None:
    """PassiveBayesAgent (0 active probes) MUST score < 15% JPR on ConfoundedForge & MarkovEquivMaze."""
    for name in ("confounded_forge", "markov_equiv_maze"):
        world = WORLDS.create(name)
        metrics = evaluate_world(
            world,
            agent_factory=PassiveBayesAgent,
            master_seed=_GATE_SEED,
            n_episodes=_EPISODES,
            support_shots=8,
        )
        assert metrics.jpr < 0.15, f"PassiveBayesAgent gamed {world.name}: JPR={metrics.jpr:.3f} >= 0.15"
        assert metrics.mean_probes == 0.0


def test_evaluator_enforces_shot_and_probe_budgets() -> None:
    """Falsifiable U4 guard: evaluator rejects K outside [5, 10] and excess probing."""
    with pytest.raises(ValueError, match="Few-shot budget"):
        evaluate_world(
            WORLDS.create("glass_bridge_trap"), SuccessBiasedMPC, master_seed=7, n_episodes=1, support_shots=12
        )

    class _OverProbingAgent:
        def fit(self, batch: EpisodeBatch, probe_fn, obs_sampler=None) -> int:  # type: ignore[no-untyped-def]
            for _ in range(batch.probe_budget + 1):
                probe_fn(batch.eval_start, batch.probe_actions[0])
            return batch.probe_budget + 1

        def predict_counterfactual(self, state: WorldState, intervention: Intervention) -> float:
            return 0.0

        def act(self, state: WorldState, actions: tuple[Action, ...]) -> Action:
            return actions[0]

        def observe_online(self, transition: Transition) -> None:
            return None

    with pytest.raises(RuntimeError, match="Probe budget exceeded"):
        evaluate_world(
            WORLDS.create("confounded_forge"), _OverProbingAgent, master_seed=7, n_episodes=1, support_shots=8
        )
