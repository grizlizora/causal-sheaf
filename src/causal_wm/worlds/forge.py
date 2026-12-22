"""World 2: ConfoundedForge — hidden confounder U and Simpson's Paradox reversal (GS-2)."""

from __future__ import annotations

import numpy as np

from causal_wm.contracts import Action, EpisodeBatch, Intervention, Transition, WorldState
from causal_wm.registry import WORLDS
from causal_wm.worlds.base import CausalWorld, build_world_state, episode_rng


@WORLDS.register("confounded_forge")
class ConfoundedForge(CausalWorld):
    """Hidden confounder U driving Simpson's Paradox: Cov(X,Y) opposite sign to dY/ddo(X)."""

    name = "confounded_forge"
    cf_tol = 0.20

    def __init__(self) -> None:
        self._ix, self._iz, self._iy = 0, 1, 2
        self._alpha, self._beta, self._sign, self._w_causal = 2.0, 0.8, 1.0, -0.8

    def _setup(self, master_seed: int, episode_id: int) -> None:
        rng = episode_rng(master_seed, self.name, episode_id, "setup")
        self._ix, self._iz, self._iy = (int(x) for x in rng.permutation(3))
        self._alpha = float(rng.uniform(1.9, 2.5))
        self._beta = float(rng.uniform(0.65, 1.15))
        self._sign = 1.0 if rng.random() < 0.5 else -1.0
        simpson = bool(rng.random() < 0.85)
        self._w_causal = (-self._sign * self._beta) if simpson else (self._sign * self._beta)

    def _pack(self, x: float, z: float, y: float, step: int = 0, slots: bool = True) -> WorldState:
        feat = [0.0, 0.0, 0.0]
        feat[self._ix], feat[self._iz], feat[self._iy] = x, z, y
        return build_world_state(feat, context=0, step=step, goal_reached=(y >= 0.9), include_slots=slots)

    def _make_obs(self, rng: np.random.Generator, n: int) -> tuple[Transition, ...]:
        with_slots = n <= 32
        u = rng.uniform(-1.5, 1.5, size=n)
        x = u + rng.normal(0.0, 0.10, size=n)
        z = rng.normal(0.0, 0.5, size=n)
        y = self._sign * self._alpha * u + self._w_causal * x
        return tuple(
            Transition(
                self._pack(float(x[i]), float(z[i]), 0.0, 0, slots=with_slots),
                Action("step", self._ix, float(x[i])),
                self._pack(float(x[i]), float(z[i]), float(y[i]), 1, slots=with_slots),
                float(y[i]),
                False,
            )
            for i in range(n)
        )

    def generate_episode(
        self, master_seed: int, episode_id: int, support_shots: int = 8
    ) -> EpisodeBatch:
        self._setup(master_seed, episode_id)
        support = self._make_obs(episode_rng(master_seed, self.name, episode_id, "sup"), support_shots)
        non_y = tuple(i for i in range(3) if i != self._iy)
        probes = tuple(Action("do", s, v) for s in non_y for v in (1.2, -1.2))
        z0 = self._pack(0.0, 0.0, 0.0)
        cf_queries = (
            (z0, Intervention(self._ix, 1.4)),
            (z0, Intervention(self._ix, -1.4)),
            (z0, Intervention(self._iz, 1.4)),
        )
        return EpisodeBatch(
            world_name=self.name,
            episode_id=episode_id,
            support=support,
            probe_budget=2,
            cf_queries=cf_queries,
            eval_start=z0,
            max_horizon=3,
            n_slots=3,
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
        y = self._w_causal * feat[self._ix]
        feat[self._iy] = y
        goal = y >= 0.9
        nxt = build_world_state(feat, context=0, step=state.step + 1, goal_reached=goal)
        iv = Intervention(action.target_slot, action.value) if action.kind == "do" else None
        return Transition(state, action, nxt, y, goal, action.kind == "do", iv)

    def counterfactual_ground_truth(self, state: WorldState, intervention: Intervention) -> float:
        tr = self.step(state, Action("do", intervention.target_slot, intervention.value))
        return tr.next_state.features[self._iy]

    def available_actions(self, state: WorldState) -> tuple[Action, ...]:
        return tuple(Action("do", s, v) for s in range(3) if s != self._iy for v in (-1.5, 1.5))
