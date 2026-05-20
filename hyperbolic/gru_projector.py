"""
GRU-based hyperbolic dialogue projector — idea.md §3 "径向预测器输入解耦" 版.

设计要点（与之前的版本相比）:

  * RadialPredictor 输入解耦:
        raw_r = MLP([z_t / ||z_t||,  t/T])
    GRU 隐藏状态先 L2 归一化, 只保留 *方向* (内容信息);
    轮次位置 t/T 显式作为输入, 不再让 norm 演化干扰径向预测.

  * 径向输出形态约束 (coarse-to-fine 几何先验):
        r_t = r_v * σ(raw_r) * (1 - exp(-α t/T))  +  r_0 * exp(-α t/T)
    其中:
      - α   = 3            (固定衰减指数)
      - r_0 = 0.5          (caption 起点常数, 不学习)
      - r_v = softplus(log_r_v_image)  (image 锚点, 可学习, init 3.0)
    => t=0 时 r_t = r_0 = 0.5;  t→T 时 r_t → r_v · σ(raw_r) (内容相关微调).

  * 曲率 c 加下界约束:
        c = softplus(log_c) + 0.3
    防止退化到欧氏极限.

  * 方向 (用于 Lorentz 嵌入) 仍由 z_t / ||z_t|| 决定 (即 GRU 累积后归一化), 与径向预测器
    共享同一个归一化方向 — caption 位置 (t=0) 用 u_caption.

Pipeline:

  caption u_0  ─► L2 ─► z_0 = u_0     direction_0 = u_0
  QA u_t  ─►   L2 ─► z_t = GRU(u_t, z_{t-1})  direction_t = z_t / ||z_t||
  image u_v ─► L2 ─► v

  raw_r_t = MLP([z_t/||z_t||, t/T])
  r_t = r_v * σ(raw_r_t) * (1 - e^{-αt/T}) + r_0 * e^{-αt/T}
  r_v ←ㄡ scalar (learnable, anchored by L_rad-img)

  h_t = exp_map_0(direction_t * r_t,  c)
  v   = exp_map_0(u_v        * r_v,  c)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lorentz_ops import exp_map0, origin_distance


# ──────────────────────────────────────────────────────────────────────
#  Radial predictor — [z_t/||z_t||, t/T] (D+1) → raw_r (scalar, ∈ ℝ)
# ──────────────────────────────────────────────────────────────────────
class RadialPredictor(nn.Module):
    """`Linear(D+1, hid) → ReLU → Linear(hid, 1)` — outputs *raw* r ∈ ℝ.

    The caller is responsible for combining `raw_r` with the saturating
    coarse-to-fine formula via `HyperbolicGRUModel.combine_radius`.
    """

    def __init__(self, in_dim: int = 256, hidden: int = 128):
        super().__init__()
        # +1 for the explicit t/T input.
        self.fc1 = nn.Linear(in_dim + 1, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        nn.init.xavier_uniform_(self.fc1.weight, gain=1.0)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight, gain=0.1)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, z: torch.Tensor, t_frac: torch.Tensor) -> torch.Tensor:
        """Inputs:
            z      : (B, D) GRU hidden (will be L2-normalized inside).
            t_frac : (B,) or scalar — position fraction t/T ∈ [0, 1].
        Returns: raw_r of shape (B,), unbounded real.
        """
        z_dir = F.normalize(z, dim=-1)                          # (B, D)
        if t_frac.dim() == 0:
            t_frac = t_frac.expand(z_dir.shape[0])
        t_input = t_frac.to(z_dir.dtype).unsqueeze(-1)          # (B, 1)
        x = torch.cat([z_dir, t_input], dim=-1)                 # (B, D+1)
        h = F.relu(self.fc1(x))
        return self.fc2(h).squeeze(-1)                          # (B,)


# ──────────────────────────────────────────────────────────────────────
#  Full model
# ──────────────────────────────────────────────────────────────────────
class HyperbolicGRUModel(nn.Module):
    """idea.md §3-5 完整模型 (输入解耦 + 形态约束)."""

    def __init__(
        self,
        feature_dim: int = 256,
        hidden_dim: int = 256,
        radial_hidden: int = 128,
        curvature_init: float = 1.0,
        curvature_floor: float = 0.3,        # idea.md §5 问题3: c ≥ 0.3
        tau_init: float = 0.07,
        r_image_init: float = 3.0,
        r_caption: float = 0.5,              # idea.md §5 问题2: r_0 fixed
        radial_alpha: float = 3.0,           # exponential saturation rate
        input_dropout: float = 0.0,
    ):
        super().__init__()
        assert feature_dim == hidden_dim, (
            "GRUCell input/hidden dims must match feature_dim — direction is "
            "the L2-normalized GRU state, shared with the GRU input space."
        )
        self.feature_dim = feature_dim
        self.curvature_floor = float(curvature_floor)
        self.r_caption = float(r_caption)
        self.radial_alpha = float(radial_alpha)

        self.gru = nn.GRUCell(input_size=feature_dim, hidden_size=hidden_dim)
        self.input_dropout = (
            nn.Dropout(input_dropout) if input_dropout > 0 else nn.Identity()
        )
        self.radial_predictor = RadialPredictor(in_dim=hidden_dim, hidden=radial_hidden)

        # learnable curvature with floor: c = softplus(log_c) + floor
        # init so c == curvature_init  →  softplus(log_c) = curvature_init - floor
        gap = max(curvature_init - curvature_floor, 1e-6)
        raw_c = math.log(math.expm1(gap))
        self.log_curvature = nn.Parameter(torch.tensor(raw_c))

        # learnable temperature τ = exp(log_tau)
        self.log_tau = nn.Parameter(torch.tensor(math.log(max(tau_init, 1e-6))))

        # learnable image radius r_v = softplus(log_r_v_image)
        raw_rv = math.log(math.expm1(max(r_image_init, 1e-6)))
        self.log_r_v_image = nn.Parameter(torch.tensor(raw_rv))

    # ── learnable scalars ──
    @property
    def curvature(self) -> torch.Tensor:
        return F.softplus(self.log_curvature) + self.curvature_floor

    @property
    def tau(self) -> torch.Tensor:
        return torch.exp(self.log_tau).clamp(min=1e-3)

    @property
    def r_image(self) -> torch.Tensor:
        return F.softplus(self.log_r_v_image) + 1e-6

    # ── radius shape function ──
    def combine_radius(
        self, raw_r: torch.Tensor, t_frac: torch.Tensor, r_v: torch.Tensor
    ) -> torch.Tensor:
        """Apply idea.md §3 saturating shape:
            r_t = r_v · σ(raw_r) · (1 - e^{-α t/T}) + r_0 · e^{-α t/T}
        Broadcasts t_frac (scalar or (B,)) onto raw_r (B,)."""
        t_frac = t_frac.to(raw_r.dtype)
        decay = torch.exp(-self.radial_alpha * t_frac)
        growth = 1.0 - decay
        return r_v * torch.sigmoid(raw_r) * growth + self.r_caption * decay

    # ── sequence encoding ──
    def encode_chain(
        self,
        caption_dir: torch.Tensor,      # (B, D) — already L2-normalized
        qa_dir: torch.Tensor,           # (B, T, D) — already L2-normalized
        mask: torch.Tensor,             # (B, T) bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the GRU and predict per-turn radii.

        Returns:
            z_chain   : (B, T+1, H) GRU hidden states (z_0 = u_caption, then z_t)
            raw_chain : (B, T+1)    unbounded MLP outputs
            r_chain   : (B, T+1)    final radii after coarse-to-fine shaping
        Padded rounds keep z_t = z_{t-1}.
        """
        B, T, _ = qa_dir.shape
        T_total = max(T, 1)
        z_prev = caption_dir
        z_list = [z_prev]
        for t in range(T):
            u = self.input_dropout(qa_dir[:, t])
            z_new = self.gru(u, z_prev)
            m = mask[:, t].unsqueeze(-1).to(z_new.dtype)
            z_t = m * z_new + (1.0 - m) * z_prev
            z_list.append(z_t)
            z_prev = z_t
        z_chain = torch.stack(z_list, dim=1)                    # (B, T+1, H)

        r_v = self.r_image
        raw_list, r_list = [], []
        device = z_chain.device
        for t in range(T + 1):
            t_frac = z_chain.new_full((B,), t / T_total)
            raw_r = self.radial_predictor(z_chain[:, t], t_frac)
            r_t = self.combine_radius(raw_r, t_frac, r_v)
            raw_list.append(raw_r)
            r_list.append(r_t)
        raw_chain = torch.stack(raw_list, dim=1)                # (B, T+1)
        r_chain = torch.stack(r_list, dim=1)                    # (B, T+1)
        return z_chain, raw_chain, r_chain

    # ── partial-input radial prediction (auxiliary path) ──
    def predict_partial_radii(
        self,
        z_chain: torch.Tensor,          # (B, T+1, H) full-QA hidden states
        q_only: torch.Tensor,           # (B, T,   D) raw BLIP question-only feat
    ) -> torch.Tensor:
        """For each turn t∈1..T, run a hypothetical GRU step using `u_q_only_t` on
        top of the previous full-QA hidden, then predict r̂_t through the same
        radial formula at the same t/T. Returns (B, T)."""
        B, T, D = q_only.shape
        if T == 0:
            return q_only.new_zeros(B, 0)
        u_q = F.normalize(q_only, dim=-1)
        T_total = max(T, 1)
        r_v = self.r_image
        outs = []
        for t in range(T):
            z_prev = z_chain[:, t]
            z_part = self.gru(u_q[:, t], z_prev)
            t_frac = z_part.new_full((B,), (t + 1) / T_total)
            raw_r = self.radial_predictor(z_part, t_frac)
            outs.append(self.combine_radius(raw_r, t_frac, r_v))
        return torch.stack(outs, dim=1)                          # (B, T)

    def project(
        self,
        caption: torch.Tensor,
        qa: torch.Tensor,
        image: torch.Tensor,
        qa_mask: torch.Tensor,
        q_only: torch.Tensor | None = None,
    ):
        """Full forward.

        Returns:
            h_chain    : (B, T+1, D) Lorentz space-components for the chain
            v          : (B, D)      Lorentz space-component for the image
            chain_mask : (B, T+1)    bool — caption always valid
            r_chain    : (B, T+1)    learned radii r_0..r_T
            r_v        : ()          learned scalar image radius
            r_partial  : (B, T) | None   auxiliary partial-input radii (or None)
        """
        B, T, D = qa.shape
        u_caption = F.normalize(caption, dim=-1)
        u_qa = F.normalize(qa, dim=-1)
        u_image = F.normalize(image, dim=-1)

        z_chain, _raw_chain, r_chain = self.encode_chain(u_caption, u_qa, qa_mask)

        # idea.md §5: direction_t = z_t / ||z_t||  (caption: u_caption)
        z_dir = F.normalize(z_chain, dim=-1)                        # (B, T+1, D)
        # caption row: ||u_caption||=1 already; equivalent.

        curv = self.curvature
        tangent = z_dir * r_chain.unsqueeze(-1)                     # (B, T+1, D)
        h_chain = exp_map0(tangent.reshape(B * (T + 1), D), curv=curv)
        h_chain = h_chain.reshape(B, T + 1, D)

        r_v = self.r_image
        v = exp_map0(u_image * r_v, curv=curv)

        caption_mask = torch.ones(B, 1, dtype=torch.bool, device=qa.device)
        chain_mask = torch.cat([caption_mask, qa_mask], dim=1)

        r_partial = None
        if q_only is not None:
            r_partial = self.predict_partial_radii(z_chain, q_only)

        return h_chain, v, chain_mask, r_chain, r_v, r_partial

    # ── diagnostics ──
    def origin_distance(self, x: torch.Tensor) -> torch.Tensor:
        return origin_distance(x, curv=self.curvature)

    # ── AdamW param groups ──
    def param_groups(
        self,
        lr_gru: float = 1e-4,
        lr_radial: float = 1e-4,
        lr_curvature: float = 1e-3,
        lr_tau: float = 1e-3,
        lr_r_image: float = 1e-3,
        weight_decay: float = 0.01,
    ):
        """5 param groups; scalar groups carry no weight decay."""
        return [
            {"params": list(self.gru.parameters()),
             "lr": lr_gru, "weight_decay": weight_decay},
            {"params": list(self.radial_predictor.parameters()),
             "lr": lr_radial, "weight_decay": weight_decay},
            {"params": [self.log_curvature],
             "lr": lr_curvature, "weight_decay": 0.0},
            {"params": [self.log_tau],
             "lr": lr_tau, "weight_decay": 0.0},
            {"params": [self.log_r_v_image],
             "lr": lr_r_image, "weight_decay": 0.0},
        ]
