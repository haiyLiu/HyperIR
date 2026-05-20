"""
Geometry-switching wrapper used for the v3 ablation suite (idea.md row 7,
"欧氏空间同架构对照").

Two implementations share a common interface:

  * `HyperbolicGeometry` : delegates to `hyperbolic.lorentz_v3` operators.
  * `EuclideanGeometry`  : drop-in Euclidean fallback — exp_o is identity,
                           distance is Euclidean L2, the "exterior angle"
                           degenerates to the Euclidean cosine angle, and
                           the entailment cone has a fixed half-aperture.

The model + losses receive a `Geometry` instance and call its methods —
that way the rest of the pipeline (W^c/W^q/W^a/W^v projections, gating MLP,
L_align/L_ent/L_rad/L_orth) is identical across both worlds, isolating the
hyperbolic contribution.

Note on the Euclidean cone:
    v3 §0 says ψ(x) shrinks as ‖x_space‖ grows (negative curvature → trees
    spread exponentially). In Euclidean space this geometric intuition is
    absent — cones are unbounded sectors. We pick ψ = π/4 as a fixed angle
    so L_ent still has a meaningful gradient; this is *the* point of the
    ablation (the "with-degenerated-sub-cone" Euclidean baseline in idea.md).
"""
from __future__ import annotations

import math
from typing import Union

import torch
import torch.nn.functional as F
from torch import Tensor

from .lorentz_v3 import (
    boundary_from_direction as _h_boundary_from_direction,
    busemann as _h_busemann,
    exp_map0 as _h_exp_map0,
    half_aperture as _h_half_aperture,
    log_map_x as _h_log_map_x,
    oxy_angle as _h_oxy_angle,
    pairwise_dist as _h_pairwise_dist,
    pairwise_oxy_angle as _h_pairwise_oxy_angle,
    parallel_transport_o_to_x as _h_pt_o_to_x,
    radial_norm as _h_radial_norm,
)

CurvatureLike = Union[float, Tensor]
_EPS = 1e-7


# ──────────────────────────────────────────────────────────────────────
#  Hyperbolic geometry (v3 default)
# ──────────────────────────────────────────────────────────────────────
class HyperbolicGeometry:
    name = "hyperbolic"

    def __init__(self, curvature_fn):
        """`curvature_fn` is a zero-arg callable returning the current c
        tensor (so the model can keep `c` learnable)."""
        self._curv_fn = curvature_fn

    @property
    def curv(self) -> Tensor:
        return self._curv_fn()

    def exp_o(self, u: Tensor) -> Tensor:
        return _h_exp_map0(u, curv=self.curv)

    def pairwise_dist(self, x: Tensor, y: Tensor) -> Tensor:
        return _h_pairwise_dist(x, y, curv=self.curv)

    def oxy_angle(self, x: Tensor, y: Tensor) -> Tensor:
        return _h_oxy_angle(x, y, curv=self.curv)

    def pairwise_oxy_angle(self, x: Tensor, y: Tensor) -> Tensor:
        return _h_pairwise_oxy_angle(x, y, curv=self.curv)

    def half_aperture(self, x: Tensor, min_radius: float = 0.1) -> Tensor:
        return _h_half_aperture(x, curv=self.curv, min_radius=min_radius)

    def radial_norm(self, x: Tensor) -> Tensor:
        return _h_radial_norm(x, curv=self.curv)

    def parallel_transport_o_to_x(self, d_at_o: Tensor, x: Tensor) -> Tensor:
        return _h_pt_o_to_x(d_at_o, x, curv=self.curv)

    def log_x(self, x: Tensor, y: Tensor) -> Tensor:
        return _h_log_map_x(x, y, curv=self.curv)

    def boundary_from_direction(self, u_hat: Tensor):
        return _h_boundary_from_direction(u_hat, curv=self.curv)

    def busemann(self, x: Tensor, xi_time: Tensor, xi_space: Tensor) -> Tensor:
        return _h_busemann(x, xi_time, xi_space, curv=self.curv)


# ──────────────────────────────────────────────────────────────────────
#  Euclidean geometry (ablation row 7)
# ──────────────────────────────────────────────────────────────────────
def _euclidean_cosine_angle(x: Tensor, y: Tensor, eps: float = _EPS) -> Tensor:
    """Diagonal Euclidean cosine angle ∠(x, y) ∈ [0, π]."""
    cos = F.cosine_similarity(x, y, dim=-1)
    return torch.acos(cos.clamp(min=-1 + eps, max=1 - eps))


def _euclidean_pairwise_cosine_angle(x: Tensor, y: Tensor, eps: float = _EPS) -> Tensor:
    """Pairwise cosine angle. Returns (B1, B2) in [0, π]."""
    xn = F.normalize(x, dim=-1)
    yn = F.normalize(y, dim=-1)
    cos = xn @ yn.T
    return torch.acos(cos.clamp(min=-1 + eps, max=1 - eps))


class EuclideanGeometry:
    """Euclidean drop-in replacement. Same surface as HyperbolicGeometry.

    Design choices for the Euclidean cone degeneration:
        * ψ is a constant `fixed_aperture` (default π/4).
        * "Exterior angle" Ξ degenerates to the Euclidean angle between
          tangent vectors (since exp_o is identity, T_o = the whole space).
        * Parallel transport is identity.
        * Busemann function uses a half-space projection along ξ:
            B_ξ(x) = -⟨x, ξ⟩  (so "deeper" along ξ ⇒ smaller B, matching the
            hyperbolic sign convention).
    """
    name = "euclidean"

    def __init__(self, fixed_aperture: float = math.pi / 4):
        self.fixed_aperture = float(fixed_aperture)

    @property
    def curv(self) -> float:
        return 0.0

    def exp_o(self, u: Tensor) -> Tensor:
        return u

    def pairwise_dist(self, x: Tensor, y: Tensor) -> Tensor:
        return torch.cdist(x, y, p=2)

    def oxy_angle(self, x: Tensor, y: Tensor) -> Tensor:
        return _euclidean_cosine_angle(x, y)

    def pairwise_oxy_angle(self, x: Tensor, y: Tensor) -> Tensor:
        return _euclidean_pairwise_cosine_angle(x, y)

    def half_aperture(self, x: Tensor, min_radius: float = 0.1) -> Tensor:
        out = x.new_full(x.shape[:-1], self.fixed_aperture)
        return out

    def radial_norm(self, x: Tensor) -> Tensor:
        return torch.linalg.vector_norm(x, dim=-1)

    def parallel_transport_o_to_x(self, d_at_o: Tensor, x: Tensor) -> Tensor:
        return d_at_o

    def log_x(self, x: Tensor, y: Tensor) -> Tensor:
        return y - x

    def boundary_from_direction(self, u_hat: Tensor):
        # In Euclidean mode we treat "boundary direction" as a unit vector.
        # Return (zero, u_hat) so downstream code can pick up u_hat alone.
        return u_hat.new_zeros(u_hat.shape[:-1]), u_hat

    def busemann(self, x: Tensor, xi_time: Tensor, xi_space: Tensor) -> Tensor:
        # Euclidean horofunction collapses to the half-space projection.
        # Smaller value ⇒ deeper along ξ (matches hyperbolic sign).
        if xi_space.dim() == 1:
            return -(x * xi_space).sum(dim=-1)
        return -(x * xi_space).sum(dim=-1)


# ──────────────────────────────────────────────────────────────────────
#  Factory
# ──────────────────────────────────────────────────────────────────────
def build_geometry(kind: str, curvature_fn=None, fixed_aperture: float = math.pi / 4):
    """Build a geometry object.

    Args:
        kind          : "hyperbolic" or "euclidean".
        curvature_fn  : zero-arg callable returning c (required for hyperbolic).
        fixed_aperture: ψ constant for the Euclidean cone (only used if
                        kind == "euclidean").
    """
    kind = (kind or "hyperbolic").lower()
    if kind == "hyperbolic":
        if curvature_fn is None:
            raise ValueError("HyperbolicGeometry needs a `curvature_fn`.")
        return HyperbolicGeometry(curvature_fn)
    if kind == "euclidean":
        return EuclideanGeometry(fixed_aperture=fixed_aperture)
    raise ValueError(f"Unknown geometry kind: {kind!r}")
