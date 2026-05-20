"""
Lorentz operators for the v3 pipeline (技术路线--v3.md §0).

This module *adds* to `hyperbolic/lorentz_ops.py` the operators v3 needs that
weren't in the v2 stack:

  * `exp_map_x`, `log_map_x`           — at a general base point x.
  * `parallel_transport_o_to_x`         — closed-form PT_{o→x} on the Lorentz
                                          model (v3 §0 公式 in `算子精确定义`).
  * `busemann`                          — B_ξ(x) = log(-c · ⟨x, ξ⟩_L), where
                                          ξ is a boundary point with ξ₀=1/√c.
  * `radial_norm`                       — r(x) = √c · d_L(o, x).
  * `boundary_from_direction`           — build a normalized boundary point
                                          ξ = (1/√c, û) from a unit space
                                          direction û.

All ops follow the *space-only* convention used by `atmg/lorentz.py`:
inputs/outputs are the space components of points on the hyperboloid; the
time component is reconstructed via x_time = √(1/c + |x_space|²).

The exterior-angle Ξ(x, y) and cone half-angle ψ(x) are already implemented
in `atmg.lorentz` as `oxy_angle` / `pairwise_oxy_angle` and `half_aperture`,
so we just re-export them here for a single-import surface.

Numerical convention: clamp acosh inputs at `1 + eps`; run all geometry in
fp32 even under AMP (the caller handles autocast disabling).
"""
from __future__ import annotations

import math
from typing import Union

import torch
from torch import Tensor

from .lorentz_ops import (
    exp_map0,
    half_aperture,
    log_map0,
    origin_distance,
    oxy_angle,
    pairwise_dist,
    pairwise_inner,
    pairwise_oxy_angle,
)

CurvatureLike = Union[float, Tensor]
_EPS = 1e-7


def _sqrt_c(curv: CurvatureLike) -> Tensor | float:
    return curv.sqrt() if isinstance(curv, Tensor) else math.sqrt(curv)


def _time(x: Tensor, curv: CurvatureLike) -> Tensor:
    """x_time = √(1/c + |x_space|²)."""
    return torch.sqrt(1.0 / curv + (x * x).sum(dim=-1))


def lorentz_inner(x: Tensor, y: Tensor, curv: CurvatureLike) -> Tensor:
    """Diagonal Lorentz inner product ⟨x,y⟩_L = -x_time·y_time + x_space·y_space."""
    xt = _time(x, curv)
    yt = _time(y, curv)
    return (x * y).sum(dim=-1) - xt * yt


# ──────────────────────────────────────────────────────────────────────
#  exp / log at a general point x
# ──────────────────────────────────────────────────────────────────────
def exp_map_x(x: Tensor, v: Tensor, curv: CurvatureLike, eps: float = _EPS) -> Tensor:
    """Exponential map at base point x (space-only convention).

    For Lorentz: exp_x(v) = cosh(√c |v|_L) x + sinh(√c |v|_L) v / (√c |v|_L)
    where |v|_L is the Lorentzian norm of the tangent vector. Since v ∈ T_xL is
    tangent (⟨x,v⟩_L = 0), |v|_L² = ⟨v,v⟩_L. We work in space components and
    reconstruct time as needed.

    Args:
        x : (..., D) base-point space components (on the hyperboloid).
        v : (..., D) tangent-vector space components at x. Caller must ensure
            v is tangent, i.e. ⟨x, v⟩_L = 0.
    Returns:
        space components of exp_x(v) on the hyperboloid.
    """
    sqrt_c = _sqrt_c(curv)
    # |v|_L² = ⟨v,v⟩_L. For a tangent vector, this equals
    #     |v_space|² - v_time² , and v_time = (x_space·v_space)/x_time.
    # So |v|_L² = |v_space|² - (x_space·v_space)² / x_time².  Always ≥ 0.
    x_time = _time(x, curv)
    vt = (x * v).sum(dim=-1) / x_time.clamp(min=eps)
    norm_sq = (v * v).sum(dim=-1) - vt * vt
    norm = torch.sqrt(norm_sq.clamp(min=eps))
    arg = (sqrt_c * norm).clamp(max=math.asinh(2 ** 15))
    cosh = torch.cosh(arg)
    sinh = torch.sinh(arg)

    # x_time component of result = cosh·x_time + sinh·v_time / (√c·norm)
    # space    component        = cosh·x_space + sinh·v_space / (√c·norm)
    coeff = (sinh / (sqrt_c * norm.clamp(min=eps))).unsqueeze(-1)
    return cosh.unsqueeze(-1) * x + coeff * v


def log_map_x(x: Tensor, y: Tensor, curv: CurvatureLike, eps: float = _EPS) -> Tensor:
    """Logarithmic map at base point x: returns the tangent vector at x
    pointing toward y, with Lorentzian norm equal to d_L(x, y).

    log_x(y) = d / sinh(d·√c) · (√c) · (y - cosh(d·√c)·x)            (Lorentz)

    where d = d_L(x, y). Returns space components of the tangent vector.
    """
    sqrt_c = _sqrt_c(curv)
    c_inner = -curv * lorentz_inner(x, y, curv)               # ≥ 1
    c_inner = c_inner.clamp(min=1.0 + eps)
    d = torch.acosh(c_inner) / sqrt_c                          # geodesic distance
    arg = (sqrt_c * d).clamp(min=eps)
    coeff = d / torch.sinh(arg).clamp(min=eps)                # (...,)
    # space component:
    return coeff.unsqueeze(-1) * (y - torch.cosh(arg).unsqueeze(-1) * x)


# ──────────────────────────────────────────────────────────────────────
#  Parallel transport from origin
# ──────────────────────────────────────────────────────────────────────
def parallel_transport_o_to_x(
    d_at_o: Tensor, x: Tensor, curv: CurvatureLike, eps: float = _EPS,
) -> Tensor:
    """Parallel-transport a tangent vector at the origin to the tangent space
    at x (Lorentz model, space-only convention).

    Per v3 §0:
        PT_{o→x}(d) = d + (⟨x, d⟩_L / (1/c - ⟨o, x⟩_L)) (o + x)

    With d ∈ T_o (so d_time=0), the inner product ⟨x,d⟩_L collapses to
        x_space · d_space.
    The origin space component is 0, so (o + x)_space = x_space and
    (o + x)_time = 1/√c + x_time. We return the space component of the
    transported vector.

    Args:
        d_at_o : (B, D) tangent-vector space components at origin
                 (time component is implicitly 0).
        x      : (B, D) base-point space components on the hyperboloid.
    Returns:
        (B, D) space components of the transported vector at x.
    """
    sqrt_c = _sqrt_c(curv)
    inv_c = 1.0 / curv if not isinstance(curv, Tensor) else curv.reciprocal()
    x_time = _time(x, curv)                                       # (B,)
    inner = (x * d_at_o).sum(dim=-1)                              # (B,)
    # ⟨o, x⟩_L = -x_time/√c, so (1/c - ⟨o,x⟩_L) = 1/c + x_time/√c.
    denom = (inv_c + x_time / sqrt_c).clamp(min=eps)
    coeff = (inner / denom).unsqueeze(-1)                         # (B, 1)
    # space component of (o + x) is just x_space.
    return d_at_o + coeff * x


def project_to_tangent_x(
    v: Tensor, x: Tensor, curv: CurvatureLike, eps: float = _EPS,
) -> Tensor:
    """Project an ambient (D,) vector onto the tangent space at x. Used after
    a parallel transport when downstream consumers want a vector that satisfies
    ⟨x, ·⟩_L = 0 to numerical tolerance.
    """
    x_time = _time(x, curv)
    # tangent-space projector: v - (⟨x,v⟩_L / ⟨x,x⟩_L) x_space, with
    # ⟨x,x⟩_L = -1/c. The time-component bookkeeping is handled implicitly
    # by the space-only convention.
    inner = ((x * v).sum(dim=-1) - x_time * 0.0)  # ⟨x,v⟩_L assuming v_time=0
    coeff = -curv * inner if not isinstance(curv, Tensor) else -curv * inner
    return v - coeff.unsqueeze(-1) * x


# ──────────────────────────────────────────────────────────────────────
#  Busemann function
# ──────────────────────────────────────────────────────────────────────
def boundary_from_direction(u_hat: Tensor, curv: CurvatureLike) -> tuple[Tensor, Tensor]:
    """Construct a normalized boundary point ξ = (ξ_0, ξ_space) on the light
    cone with ξ_0 = 1/√c (matching the hyperboloid's origin scale) and
    ξ_space = û (a unit vector). Returns (ξ_time, ξ_space).

    Light-cone check: ⟨ξ, ξ⟩_L = -ξ_time² + |ξ_space|² = -1/c + 1 = 1 - 1/c
    only equals 0 when c = 1. v3 §2.3 normalizes ξ_0 = 1/√c so that
    -c·⟨h, ξ⟩_L > 0 for all hyperboloid points and the Busemann function
    stays well-defined. We follow that convention.
    """
    sqrt_c = _sqrt_c(curv)
    if isinstance(sqrt_c, Tensor):
        xi_time = sqrt_c.reciprocal().expand(u_hat.shape[:-1])
    else:
        xi_time = u_hat.new_full(u_hat.shape[:-1], 1.0 / sqrt_c)
    return xi_time, u_hat


def busemann(x: Tensor, xi_time: Tensor, xi_space: Tensor,
             curv: CurvatureLike, eps: float = _EPS) -> Tensor:
    """Busemann function B_ξ(x) = log(-c·⟨x, ξ⟩_L).

    Smaller B_ξ(x) ⇒ x is *deeper* along ξ (v3 §0). Inputs are space-only.

    Args:
        x        : (B, D) hyperboloid space components.
        xi_time  : (B,) or scalar — boundary time component.
        xi_space : (B, D) or (D,) — boundary space component (unit vector).
    """
    x_time = _time(x, curv)
    if xi_space.dim() == 1:
        inner = (x * xi_space).sum(dim=-1) - x_time * xi_time
    else:
        inner = (x * xi_space).sum(dim=-1) - x_time * xi_time
    val = (-curv * inner).clamp(min=eps)
    return torch.log(val)


# ──────────────────────────────────────────────────────────────────────
#  Radial coordinate
# ──────────────────────────────────────────────────────────────────────
def radial_norm(x: Tensor, curv: CurvatureLike, eps: float = _EPS) -> Tensor:
    """r(x) = √c · d_L(o, x) — the dimensionless radius used by v3 §0/§1.3."""
    sqrt_c = _sqrt_c(curv)
    return sqrt_c * origin_distance(x, curv=curv, eps=eps)


# ──────────────────────────────────────────────────────────────────────
#  Re-exports
# ──────────────────────────────────────────────────────────────────────
__all__ = [
    "exp_map0",
    "log_map0",
    "exp_map_x",
    "log_map_x",
    "parallel_transport_o_to_x",
    "project_to_tangent_x",
    "boundary_from_direction",
    "busemann",
    "radial_norm",
    "origin_distance",
    "lorentz_inner",
    "pairwise_inner",
    "pairwise_dist",
    "oxy_angle",
    "pairwise_oxy_angle",
    "half_aperture",
]
