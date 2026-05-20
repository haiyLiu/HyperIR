"""
Lorentz model operators used by the coarse-to-fine hyperbolic training pipeline.

Re-exports the space-component Lorentz operations from `atmg-master/atmg/lorentz.py`
(which already implements `exp_map0`, `pairwise_dist`, `oxy_angle`,
`pairwise_oxy_angle`, `half_aperture`, etc. in the "space-only" convention where
the time dimension is derived from the constraint
`x_time = sqrt(1/c + |x_space|^2)`).

Also provides a small extra helper (`origin_distance`) for the radial
monotonicity / root losses — the hyperbolic distance of a point from the
origin, which reduces to `acosh(sqrt(c) * x_time) / sqrt(c)`.

Numerical convention (from idea.md §7):
  - clamp acosh inputs with min = 1 + eps
  - all geometry ops should run in float32 even under AMP
"""
from __future__ import annotations

import math
import os
import sys
from typing import Union

import torch
from torch import Tensor

# Make the sibling `atmg-master` project importable without installing it.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_ATMG_ROOT = os.path.join(_REPO_ROOT, "atmg-master")
if _ATMG_ROOT not in sys.path:
    sys.path.insert(0, _ATMG_ROOT)

from atmg.lorentz import (  # noqa: E402
    exp_map0,
    half_aperture,
    log_map0,
    oxy_angle,
    pairwise_dist,
    pairwise_inner,
    pairwise_oxy_angle,
)

CurvatureLike = Union[float, Tensor]


def origin_distance(x: Tensor, curv: CurvatureLike = 1.0, eps: float = 1e-6) -> Tensor:
    """Hyperbolic distance from a point to the origin of the hyperboloid.

    `r(x) = d_L(x, 0) = acosh(sqrt(c) * x_time) / sqrt(c)`
    where `x_time = sqrt(1/c + |x_space|^2)`.
    """
    sqrt_c = curv.sqrt() if isinstance(curv, Tensor) else math.sqrt(curv)
    x_time = torch.sqrt(1.0 / curv + torch.sum(x * x, dim=-1))
    return torch.acosh(torch.clamp(sqrt_c * x_time, min=1.0 + eps)) / sqrt_c


__all__ = [
    "exp_map0",
    "log_map0",
    "pairwise_inner",
    "pairwise_dist",
    "oxy_angle",
    "pairwise_oxy_angle",
    "half_aperture",
    "origin_distance",
]
