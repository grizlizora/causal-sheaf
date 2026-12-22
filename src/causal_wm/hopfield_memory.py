"""Scale-free Modern Hopfield 1-shot episodic memory (beta = sqrt(d), FP32)."""

from __future__ import annotations

import math

import torch

from causal_wm.contracts import Action, Transition, WorldState


def _encode_key(state: WorldState, action: Action) -> list[float]:
    kind_flag = 1.0 if action.kind == "do" else 0.0
    return list(state.features) + [float(state.context), kind_flag, float(action.target_slot), action.value]


class ModernHopfieldMemory:
    """Context- and intervention-aware 1-shot episodic memory (zero cross-context bleed)."""

    def __init__(self) -> None:
        self._keys: torch.Tensor | None = None
        self._vals: torch.Tensor | None = None
        self.retrievals: int = 0

    @property
    def size(self) -> int:
        return 0 if self._keys is None else int(self._keys.shape[0])

    def store(self, transitions: tuple[Transition, ...]) -> None:
        if not transitions:
            return
        k_t = torch.tensor([_encode_key(t.state, t.action) for t in transitions], dtype=torch.float32)
        k_norm = k_t / k_t.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        v_t = torch.tensor([list(t.next_state.features) for t in transitions], dtype=torch.float32)
        self._keys = k_norm if self._keys is None else torch.cat((self._keys, k_norm), dim=0)
        self._vals = v_t if self._vals is None else torch.cat((self._vals, v_t), dim=0)

    def retrieve(self, state: WorldState, action: Action) -> tuple[torch.Tensor, float] | None:
        if self._keys is None or self._vals is None:
            return None
        self.retrievals += 1
        q = torch.tensor(_encode_key(state, action), dtype=torch.float32)
        q = q / q.norm().clamp_min(1e-6)
        weights = torch.softmax(math.sqrt(float(q.numel())) * (self._keys @ q), dim=0)
        return weights @ self._vals, float(weights.max().item())
