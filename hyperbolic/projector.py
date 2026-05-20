"""
Hyperbolic projection module (idea.md §4).

Projects any Euclidean encoder feature onto the Lorentz manifold through:

    euclidean feat -> 2-layer MLP (GELU) -> optional scale -> exp_map0 -> Lorentz point

Design notes (from idea.md §4):
  - Image and text use *independent* MLPs but share a *single* learnable
    curvature `c` (they must live in the same hyperbolic space).
  - Curvature is parameterised via `softplus(log_c)` with init 1.0. It gets a
    larger learning rate than the projection MLPs.
  - Learnable scalar `scale` (init 1.0) multiplies the tangent-space vector
    before `exp_map0` when the encoder output is L2-normalised (e.g. BLIP/CLIP
    ITC head). Without it every point lands on the same radial shell — a
    latent collapse.
  - This module is *encoder-agnostic*: callers just pass euclidean feature
    tensors of shape `(..., d_enc)`. Any encoder pre/post-processing (dialog
    history concatenation, GRU aggregation) lives in the adapter layer.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lorentz_ops import exp_map0, origin_distance


class ProjectionHead(nn.Module):
    """2-layer GELU MLP + optional learnable scale, outputs a tangent vector."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int | None = None,
                 use_scale: bool = True, init_gain: float = 0.5):
        super().__init__()
        hidden_dim = hidden_dim or max(in_dim, out_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=init_gain)
                nn.init.zeros_(m.bias)

        if use_scale:
            # Learnable scalar applied to the tangent vector; softplus to keep > 0.
            # log-space init so that softplus(raw_scale) ≈ 1.0 initially.
            self.raw_scale = nn.Parameter(torch.tensor(math.log(math.e - 1.0)))
        else:
            self.register_parameter("raw_scale", None)

    @property
    def scale(self) -> torch.Tensor | None:
        if self.raw_scale is None:
            return None
        return F.softplus(self.raw_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.mlp(x)
        if self.raw_scale is not None:
            v = v * self.scale
        return v


class HyperbolicProjector(nn.Module):
    """Encoder-agnostic projector onto the Lorentz hyperboloid.

    Call `project_dialog(feat)` and `project_image(feat)` with Euclidean
    features from any vision-language encoder. The module handles:

      * independent image / text MLPs,
      * a shared learnable curvature,
      * optional learnable scale (see `use_scale`),
      * exp_map at the origin.

    Returns Lorentz *space components* (shape `(..., d_out)`); the time
    component is implicit via `x_time = sqrt(1/c + |x_space|^2)`.
    """

    def __init__(
        self,
        encoder_dim: int,
        hyperbolic_dim: int = 128,
        hidden_dim: int | None = None,
        curvature_init: float = 1.0,
        use_scale: bool = True,
        freeze_curvature: bool = False,
    ):
        super().__init__()
        self.encoder_dim = encoder_dim
        self.hyperbolic_dim = hyperbolic_dim

        # softplus-parameterised curvature so that c > 0 always.
        # softplus(x) = log(1 + exp(x)) ; we want softplus(raw) = curvature_init.
        raw_init = math.log(math.expm1(max(curvature_init, 1e-6)))
        self.raw_curvature = nn.Parameter(
            torch.tensor(raw_init), requires_grad=not freeze_curvature,
        )

        self.text_head = ProjectionHead(
            encoder_dim, hyperbolic_dim, hidden_dim=hidden_dim, use_scale=use_scale,
        )
        self.image_head = ProjectionHead(
            encoder_dim, hyperbolic_dim, hidden_dim=hidden_dim, use_scale=use_scale,
        )

    # ─── curvature helpers ───

    @property
    def curvature(self) -> torch.Tensor:
        return F.softplus(self.raw_curvature) + 1e-6

    def freeze_curvature(self, freeze: bool = True) -> None:
        self.raw_curvature.requires_grad = not freeze

    # ─── projection ───

    def project_dialog(self, x: torch.Tensor) -> torch.Tensor:
        v = self.text_head(x)
        return exp_map0(v, curv=self.curvature)

    def project_image(self, x: torch.Tensor) -> torch.Tensor:
        v = self.image_head(x)
        return exp_map0(v, curv=self.curvature)

    # ─── convenience ───

    def origin_distance(self, x: torch.Tensor) -> torch.Tensor:
        """`r(x) = d_L(x, origin)` — used by metrics and radial losses."""
        return origin_distance(x, curv=self.curvature)

    def param_groups(self, base_lr: float, curvature_lr: float,
                     scale_lr: float | None = None,
                     weight_decay: float = 0.01):
        """Return AdamW parameter groups with idea.md §6.1 recommended LRs."""
        mlp_params, scale_params = [], []
        for head in (self.text_head, self.image_head):
            for name, p in head.named_parameters():
                if name == "raw_scale":
                    scale_params.append(p)
                else:
                    mlp_params.append(p)

        groups = [
            {"params": mlp_params, "lr": base_lr, "weight_decay": weight_decay},
            {"params": [self.raw_curvature], "lr": curvature_lr, "weight_decay": 0.0},
        ]
        if scale_params:
            groups.append({
                "params": scale_params,
                "lr": scale_lr if scale_lr is not None else base_lr,
                "weight_decay": 0.0,
            })
        return groups
