"""World 4: MarkovEquivMaze — two coupled 3-node Markov-equivalent DAG components."""

from __future__ import annotations

import math

import numpy as np

from causal_wm.contracts import Action, EpisodeBatch, Intervention, Transition, WorldState
from causal_wm.registry import WORLDS
from causal_wm.worlds.base import CausalWorld, build_world_state, episode_rng


@WORLDS.register("markov_equiv_maze")
class MarkovEquivMaze(CausalWorld):
    """Two coupled 3-node Markov-equivalent DAG components (9 equiv classes, P=2 probes)."""

    name = "markov_equiv_maze"
    cf_tol = 0.25
    _r = 0.85

    def __init__(self) -> None:
        self._c1, self._c2, self._iy = (0, 1, 2), (3, 4, 5), 6
        self._d1, self._d2 = 0, 0

    def _setup(self, master_seed: int, episode_id: int) -> None:
        rng = episode_rng(master_seed, self.name, episode_id, "setup")
        p = [int(x) for x in rng.permutation(7)]
        self._c1, self._c2, self._iy = (p[0], p[1], p[2]), (p[3], p[4], p[5]), p[6]
        self._d1, self._d2 = int(rng.integers(0, 3)), int(rng.integers(0, 3))

    def _sample_comp_batch(self, z: np.ndarray, dag: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u, e1, e2, s = z[:, 0], z[:, 1], z[:, 2], math.sqrt(1.0 - self._r * self._r)
        if dag == 0:
            a = u
            b = self._r * a + s * e1
            return a, b, self._r * b + s * e2
        if dag == 1:
            return self._r * u + s * e1, u, self._r * u + s * e2
        b = self._r * u + s * e1
        return self._r * b + s * e2, b, u

    def _propagate(
        self, feat: list[float], comp: tuple[int, int, int], dag: int, slot: int, val: float
    ) -> None:
        a, b, c = comp
        if slot not in comp:
            return
        feat[slot] = val
        if dag == 0 and slot == a:
            feat[b], feat[c] = self._r * val, self._r * self._r * val
        elif dag == 0 and slot == b:
            feat[c] = self._r * val
        elif dag == 1 and slot == b:
            feat[a], feat[c] = self._r * val, self._r * val
        elif dag == 2 and slot == c:
            feat[b], feat[a] = self._r * val, self._r * self._r * val
        elif dag == 2 and slot == b:
            feat[a] = self._r * val

    def _make_obs(self, rng: np.random.Generator, n: int) -> tuple[Transition, ...]:
        """Exact Markov-equivalent observational samples across ALL K in [5, 10] and 1000x."""
        if n >= 7:
            z = rng.normal(0.0, 1.0, size=(n, 6))
            u_m, _, vt_m = np.linalg.svd(z - z.mean(axis=0, keepdims=True), full_matrices=False)
            z = math.sqrt(float(n)) * (u_m @ vt_m)
            z1, z2 = z[:, :3], z[:, 3:]
        else:
            # In rank-(n-1) >= 4 space, build two exact I_3 blocks sharing only orthogonal noise axes.
            raw = rng.normal(0.0, 1.0, size=(n, 4))
            u_m, _, _ = np.linalg.svd(raw - raw.mean(axis=0, keepdims=True), full_matrices=False)
            v = math.sqrt(float(n)) * u_m[:, :4]
            z1 = np.stack((v[:, 0], v[:, 1], v[:, 2]), axis=1)
            z2 = np.stack((v[:, 3], v[:, 2], v[:, 1]), axis=1)
        mat = np.zeros((n, 7), dtype=np.float64)
        # Apply identical Markov-equivalent Cholesky factor (dag=0 distribution == dag=1 == dag=2).
        for comp, z_sub in ((self._c1, z1), (self._c2, z2)):
            for slot, col in zip(comp, self._sample_comp_batch(z_sub, 0), strict=True):
                mat[:, slot] = col
        m1 = np.clip(np.min(mat[:, list(self._c1)], axis=1), 0.0, 1.0)
        m2 = np.clip(np.min(mat[:, list(self._c2)], axis=1), 0.0, 1.0)
        mat[:, self._iy] = 0.5 * m1 + 0.5 * m2
        with_slots, act = n <= 32, Action("step", self._iy, 0.0)
        return tuple(
            Transition(
                s0 := build_world_state(
                    mat[i], 0, 0, goal_reached=bool(m1[i] >= 1.0 and m2[i] >= 1.0), include_slots=with_slots
                ),
                act, s0, float(mat[i, self._iy]), False,
            )
            for i in range(n)
        )

    def generate_episode(
        self, master_seed: int, episode_id: int, support_shots: int = 8
    ) -> EpisodeBatch:
        self._setup(master_seed, episode_id)
        support = self._make_obs(episode_rng(master_seed, self.name, episode_id, "sup"), support_shots)
        z0 = build_world_state([0.0] * 7, 0, 0)
        probes = tuple(Action("do", s, 2.0) for s in range(7) if s != self._iy)
        r1, nr1, r2 = self._c1[self._d1], self._c1[(self._d1 + 1) % 3], self._c2[self._d2]
        cf_q = ((z0, Intervention(r1, 2.0)), (z0, Intervention(nr1, 2.0)), (z0, Intervention(r2, 2.0)))
        return EpisodeBatch(self.name, episode_id, support, 2, cf_q, z0, 2, 7, self._iy, probes)

    def sample_observational(
        self, master_seed: int, episode_id: int, n_samples: int
    ) -> tuple[Transition, ...]:
        self._setup(master_seed, episode_id)
        return self._make_obs(episode_rng(master_seed, self.name, episode_id, f"obs_{n_samples}"), n_samples)

    def step(self, state: WorldState, action: Action) -> Transition:
        f = list(state.features)
        self._propagate(f, self._c1, self._d1, action.target_slot, action.value)
        self._propagate(f, self._c2, self._d2, action.target_slot, action.value)
        m1 = float(np.clip(min(f[s] for s in self._c1), 0.0, 1.0))
        m2 = float(np.clip(min(f[s] for s in self._c2), 0.0, 1.0))
        f[self._iy] = 0.5 * m1 + 0.5 * m2
        goal = m1 >= 1.0 and m2 >= 1.0
        s1 = build_world_state(f, 0, state.step + 1, goal_reached=goal, prev_state=state)
        iv = Intervention(action.target_slot, action.value) if action.kind == "do" else None
        return Transition(state, action, s1, f[self._iy], goal, action.kind == "do", iv)

    def counterfactual_ground_truth(self, state: WorldState, intervention: Intervention) -> float:
        tr = self.step(state, Action("do", intervention.target_slot, intervention.value))
        return tr.next_state.features[self._iy]

    def available_actions(self, state: WorldState) -> tuple[Action, ...]:
        return tuple(Action("do", s, 2.0) for s in range(7) if s != self._iy)
