"""World 1: HybridLockbox — conjunctive rule + 100%-correlated decoy beacon D (L4)."""

from __future__ import annotations

import numpy as np

from causal_wm.contracts import Action, EpisodeBatch, Intervention, Transition, WorldState
from causal_wm.registry import WORLDS
from causal_wm.worlds.base import CausalWorld, build_world_state, episode_rng


@WORLDS.register("hybrid_lockbox")
class HybridLockbox(CausalWorld):
    """Conjunctive rule (A > tau_A AND B > tau_B -> Y) + 100%-correlated decoy beacon D."""

    name = "hybrid_lockbox"
    cf_tol = 0.20

    def __init__(self) -> None:
        self._ia, self._ib, self._id, self._iy = 0, 1, 2, 3
        self._tau_a, self._tau_b = 1.0, 1.0

    def _setup(self, master_seed: int, episode_id: int) -> None:
        rng = episode_rng(master_seed, self.name, episode_id, "setup")
        self._ia, self._ib, self._id, self._iy = (int(x) for x in rng.permutation(4))
        self._tau_a = float(rng.uniform(0.75, 1.25))
        self._tau_b = float(rng.uniform(0.75, 1.25))

    def _pack(self, a: float, b: float, d: float, y: float, step: int = 0, slots: bool = True) -> WorldState:
        feat = [0.0, 0.0, 0.0, 0.0]
        feat[self._ia], feat[self._ib], feat[self._id], feat[self._iy] = a, b, d, y
        return build_world_state(feat, context=0, step=step, goal_reached=(y >= 0.5), include_slots=slots)

    def _make_obs(self, rng: np.random.Generator, n: int) -> tuple[Transition, ...]:
        with_slots = n <= 32
        qs, ua, ub = np.arange(n) % 4, rng.random(n), rng.random(n)
        a_hi, b_hi = (qs == 0) | (qs == 1), (qs == 0) | (qs == 2)
        a_arr = np.where(a_hi, self._tau_a + 0.15 + ua * (1.80 - self._tau_a), 0.05 + ua * (self._tau_a - 0.20))
        b_arr = np.where(b_hi, self._tau_b + 0.15 + ub * (1.80 - self._tau_b), 0.05 + ub * (self._tau_b - 0.20))
        y_arr = ((a_arr > self._tau_a) & (b_arr > self._tau_b)).astype(np.float64)
        act = Action("step", self._iy, 1.0)
        return tuple(
            Transition(
                self._pack(float(a_arr[i]), float(b_arr[i]), float(y_arr[i]), 0.0, 0, slots=with_slots),
                act,
                self._pack(
                    float(a_arr[i]), float(b_arr[i]), float(y_arr[i]), float(y_arr[i]), 1, slots=with_slots
                ),
                float(y_arr[i]),
                bool(y_arr[i] >= 0.5),
            )
            for i in range(n)
        )

    def generate_episode(
        self, master_seed: int, episode_id: int, support_shots: int = 8
    ) -> EpisodeBatch:
        self._setup(master_seed, episode_id)
        support = self._make_obs(episode_rng(master_seed, self.name, episode_id, "sup"), support_shots)
        non_y = tuple(i for i in range(4) if i != self._iy)
        probes = tuple(Action("do", s, 1.8) for s in non_y) + tuple(Action("do", s, 0.1) for s in non_y)
        cf_queries = (
            (self._pack(0.2, 0.2, 0.0, 0.0), Intervention(self._id, 1.8)),
            (self._pack(1.8, 1.8, 1.0, 0.0), Intervention(self._id, 0.0)),
            (self._pack(1.8, 0.2, 0.0, 0.0), Intervention(self._ib, 1.8)),
        )
        return EpisodeBatch(
            world_name=self.name,
            episode_id=episode_id,
            support=support,
            probe_budget=2,
            cf_queries=cf_queries,
            eval_start=self._pack(0.2, 0.2, 0.0, 0.0),
            max_horizon=4,
            n_slots=4,
            target_slot=self._iy,
            probe_actions=probes,
        )

    def sample_observational(
        self, master_seed: int, episode_id: int, n_samples: int
    ) -> tuple[Transition, ...]:
        self._setup(master_seed, episode_id)
        rng = episode_rng(master_seed, self.name, episode_id, f"obs_{n_samples}")
        return self._make_obs(rng, n_samples)

    def step(self, state: WorldState, action: Action) -> Transition:
        feat = list(state.features)
        if action.target_slot != self._iy:
            feat[action.target_slot] = float(action.value)
        y = 1.0 if (feat[self._ia] > self._tau_a and feat[self._ib] > self._tau_b) else 0.0
        feat[self._iy] = y
        nxt = build_world_state(feat, context=0, step=state.step + 1, goal_reached=(y >= 0.5))
        iv = Intervention(action.target_slot, action.value) if action.kind == "do" else None
        return Transition(state, action, nxt, y, y >= 0.5, action.kind == "do", iv)

    def counterfactual_ground_truth(self, state: WorldState, intervention: Intervention) -> float:
        tr = self.step(state, Action("do", intervention.target_slot, intervention.value))
        return tr.next_state.features[self._iy]

    def available_actions(self, state: WorldState) -> tuple[Action, ...]:
        return tuple(Action("step", s, 1.8) for s in range(4) if s != self._iy)
