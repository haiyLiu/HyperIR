"""Hyperbolic dialog package.

Two stacks live side by side:

  * v2 (legacy): `HyperbolicGRUModel` + `compute_all_losses` — GRU-based
    radial-predictor pipeline. Kept for back-compat; not used by v3 train/test.

  * v3 (current): `HyperbolicV3Model` + `compute_v3_losses` — tangent-space
    accumulation with W^c/W^q/W^a/W^v projections (技术路线--v3.md).
"""
# ── v3 stack ──
from .lorentz_v3 import (
    boundary_from_direction,
    busemann,
    exp_map_x,
    log_map_x,
    parallel_transport_o_to_x,
    radial_norm,
)
from .losses_v3 import (
    angular_alignment_loss,
    compute_v3_losses,
    entailment_chain_loss,
    qa_orthogonality_loss,
    radial_chain_loss,
)
from .model_v3 import HyperbolicV3Model

# ── v2 (legacy) stack ──
from .gru_projector import HyperbolicGRUModel, RadialPredictor
from .losses import (
    compute_all_losses,
    contrastive_loss,
    directional_convergence_loss,
    entailment_loss,
    partial_radius_loss,
    radial_cap_loss,
    radial_image_loss,
    radial_step_loss,
)
from .lorentz_ops import (
    exp_map0,
    half_aperture,
    log_map0,
    origin_distance,
    oxy_angle,
    pairwise_dist,
    pairwise_oxy_angle,
)
from .metrics import (
    hyperbolic_distance_curve,
    radial_curve,
    radial_progress,
    radius_stats,
    retrieval_recall,
)
from .schedule import lr_lambda_factory

__all__ = [
    # v3
    "HyperbolicV3Model",
    "compute_v3_losses",
    "angular_alignment_loss",
    "entailment_chain_loss",
    "radial_chain_loss",
    "qa_orthogonality_loss",
    "exp_map_x",
    "log_map_x",
    "parallel_transport_o_to_x",
    "boundary_from_direction",
    "busemann",
    "radial_norm",
    # v2 (legacy)
    "HyperbolicGRUModel",
    "RadialPredictor",
    "contrastive_loss",
    "radial_step_loss",
    "radial_image_loss",
    "radial_cap_loss",
    "entailment_loss",
    "directional_convergence_loss",
    "partial_radius_loss",
    "compute_all_losses",
    "exp_map0",
    "log_map0",
    "pairwise_dist",
    "oxy_angle",
    "pairwise_oxy_angle",
    "half_aperture",
    "origin_distance",
    "radius_stats",
    "radial_progress",
    "radial_curve",
    "hyperbolic_distance_curve",
    "retrieval_recall",
    "lr_lambda_factory",
]
