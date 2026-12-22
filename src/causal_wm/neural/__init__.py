"""Neural drop-in CausalSheafLayer(nn.Module) and sub-organs."""

from causal_wm.neural.attach import (
    AttachedSheafHandle,
    attach_to_model,
    load_augmented_model,
    save_augmented_adapter,
)
from causal_wm.neural.confounder_synth import LatentConfounderSynthesizer
from causal_wm.neural.cow_adapter import CoWFastLinear, project_nullspace_grad, to_linalg64
from causal_wm.neural.cycle_bridge import (
    CycleUngrounder,
    cycle_consistency_loss,
    detect_invariant_mask,
    invariant_locked_residual,
)
from causal_wm.neural.regime_gate import ImmuneRegimeGate
from causal_wm.neural.sheaf_layer import CausalSheafLayer, SheafLayerOutput
from causal_wm.neural.slot_grounder import (
    SlotConceptGrounder,
    anti_collapse_loss,
    effective_rank,
    simnorm,
)
from causal_wm.neural.sparse_router import AdaptiveSparseRouter

__all__ = [
    "AdaptiveSparseRouter",
    "AttachedSheafHandle",
    "CausalSheafLayer",
    "CoWFastLinear",
    "CycleUngrounder",
    "ImmuneRegimeGate",
    "LatentConfounderSynthesizer",
    "SheafLayerOutput",
    "SlotConceptGrounder",
    "anti_collapse_loss",
    "attach_to_model",
    "cycle_consistency_loss",
    "detect_invariant_mask",
    "effective_rank",
    "invariant_locked_residual",
    "load_augmented_model",
    "project_nullspace_grad",
    "save_augmented_adapter",
    "simnorm",
    "to_linalg64",
]
