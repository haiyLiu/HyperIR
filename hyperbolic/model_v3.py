"""
v3 hyperbolic dialog model (技术路线--v3.md §1.2) with idea.md ablation knobs.

Pipeline:

    u_0       = W^c · f_t(caption)                         ∈ T_o L^n_c
    Δu_t      = W^q · f_t(q_t) + W^a · f_t(a_t)            ∈ T_o L^n_c
    α_t       = σ(MLP([u_{t-1} ; Δu_t]))                   gating gate
    u_t       = u_{t-1} + α_t · Δu_t
    h_t       = exp_o^c(u_t)                               ∈ L^n_c

    v         = exp_o^c(W^v · f_v(image))

Ablation flags (idea.md):
    geometry      : "hyperbolic" (default) | "euclidean" — geometry-switch.
                    Euclidean mode makes `exp_o` identity, distance L2, Ξ
                    the Euclidean angle, ψ a fixed scalar. Tests "double-
                    hyperbolic contribution" (idea.md row 7).
    merge_qa      : True  → W^q and W^a share a single matrix W_qa applied
                    to (q_feat + a_feat) / 2 (idea.md row 6, "q/a 解耦 vs
                    合并 W_proj").
    no_increment  : True  → replace the gated tangent-space accumulation by
                    a bag-of-rounds mean (no gate, no recurrence). Tests the
                    necessity of §1.2 incremental encoding (idea.md row 5).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import build_geometry


class HyperbolicV3Model(nn.Module):
    """v3 §1.2 model with optional ablation switches (idea.md)."""

    def __init__(
        self,
        feature_dim: int = 256,
        tangent_dim: int | None = None,
        curvature_init: float = 1.0,
        curvature_floor: float = 0.1,
        curvature_cap: float = 10.0,
        tau_init: float = 0.07,
        gate_hidden: int = 256,
        learn_curvature: bool = True,
        proj_init_gain: float = 0.5,
        *,
        # ── ablation flags (idea.md) ─────────────────────────────────
        geometry: str = "hyperbolic",     # row 7
        merge_qa: bool = False,           # row 6
        no_increment: bool = False,       # row 5
        euclidean_aperture: float = math.pi / 4,  # ψ const in Euclidean mode
    ):
        super().__init__()
        n = tangent_dim or feature_dim
        self.feature_dim = feature_dim
        self.tangent_dim = n
        self.curvature_floor = float(curvature_floor)
        self.curvature_cap = float(curvature_cap)
        self.merge_qa = bool(merge_qa)
        self.no_increment = bool(no_increment)
        self.geometry_kind = str(geometry).lower()

        # Linear projections — no bias to keep ‖u_t‖ ≈ 0 when input feats are 0.
        self.W_c = nn.Linear(feature_dim, n, bias=False)
        if self.merge_qa:
            # Row 6 ablation: a single W_qa shared by q and a.
            self.W_qa = nn.Linear(feature_dim, n, bias=False)
            # Aliases so external code that reads .W_q / .W_a still works.
            self.W_q = self.W_qa
            self.W_a = self.W_qa
            init_targets = [self.W_c, self.W_qa, ]
        else:
            self.W_q = nn.Linear(feature_dim, n, bias=False)
            self.W_a = nn.Linear(feature_dim, n, bias=False)
            init_targets = [self.W_c, self.W_q, self.W_a]
        self.W_v = nn.Linear(feature_dim, n, bias=False)
        init_targets.append(self.W_v)
        for w in init_targets:
            nn.init.xavier_uniform_(w.weight, gain=proj_init_gain)

        # gating MLP. Skipped (replaced by α≡1/(t+1) running average) when
        # `no_increment=True`. We still build it so checkpoints carry the
        # parameters; gate values are simply ignored in the forward path.
        self.gate = nn.Sequential(
            nn.Linear(2 * n, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, 1),
        )
        nn.init.zeros_(self.gate[-1].bias)
        nn.init.xavier_uniform_(self.gate[-1].weight, gain=0.1)

        # learnable curvature c = softplus(log_c) + floor
        if learn_curvature and self.geometry_kind == "hyperbolic":
            gap = max(curvature_init - curvature_floor, 1e-4)
            raw_c = math.log(math.expm1(gap))
            self.log_curvature = nn.Parameter(torch.tensor(raw_c))
        else:
            self.register_buffer(
                "_const_curvature",
                torch.tensor(float(curvature_init)),
            )
            self.log_curvature = None  # type: ignore[assignment]

        # learnable temperature τ = exp(log_tau)
        self.log_tau = nn.Parameter(torch.tensor(math.log(max(tau_init, 1e-6))))

        # Build geometry handle. Hyperbolic geometry needs a live curvature
        # callable so c can stay learnable.
        self.geometry = build_geometry(
            self.geometry_kind,
            curvature_fn=(lambda: self.curvature) if self.geometry_kind == "hyperbolic" else None,
            fixed_aperture=euclidean_aperture,
        )

    # ── learnable scalars ──
    @property
    def curvature(self) -> torch.Tensor:
        if self.log_curvature is None:
            return self._const_curvature
        c = F.softplus(self.log_curvature) + self.curvature_floor
        return c.clamp(max=self.curvature_cap)

    @property
    def tau(self) -> torch.Tensor:
        return torch.exp(self.log_tau).clamp(min=1e-3)

    # ── encoders ──
    def encode_caption(self, caption_feat: torch.Tensor) -> torch.Tensor:
        return self.W_c(caption_feat)

    def encode_qa_increment(
        self, q_feat: torch.Tensor, a_feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (Δu, W^q · f(q), W^a · f(a)). In merge_qa mode both side
        outputs come from the shared W_qa applied to the q and a inputs
        separately — that still lets L_orth measure cosine(W_qa(q), W_qa(a))
        even when the projections are tied (so the orth metric is meaningful
        for the merged ablation)."""
        if self.merge_qa:
            wqa = self.W_qa(q_feat) + self.W_qa(a_feat)
            return wqa, self.W_qa(q_feat), self.W_qa(a_feat)
        wq = self.W_q(q_feat)
        wa = self.W_a(a_feat)
        return wq + wa, wq, wa

    def encode_image(self, image_feat: torch.Tensor) -> torch.Tensor:
        return self.W_v(image_feat)

    # ── chain forward ──
    def forward_chain(
        self,
        caption: torch.Tensor,           # (B, D)
        q_feats: torch.Tensor,           # (B, T, D)
        a_feats: torch.Tensor,           # (B, T, D)
        image: torch.Tensor,             # (B, D)
        qa_mask: torch.Tensor,           # (B, T) bool
    ):
        B, T, _ = q_feats.shape

        u0 = self.encode_caption(caption)                     # (B, n)
        u_prev = u0
        u_list = [u0]
        wq_list, wa_list, alpha_list = [], [], []

        if self.no_increment:
            # idea.md row 5: bag-of-rounds. u_t = u_0 + mean over valid τ≤t.
            sum_delta = caption.new_zeros(u0.shape)
            n_seen = caption.new_zeros(B, 1)
            for t in range(T):
                delta_u, wq_t, wa_t = self.encode_qa_increment(
                    q_feats[:, t], a_feats[:, t]
                )
                m = qa_mask[:, t].to(delta_u.dtype).unsqueeze(-1)
                sum_delta = sum_delta + m * delta_u
                n_seen = n_seen + m
                mean_so_far = sum_delta / n_seen.clamp(min=1.0)
                u_t = u0 + mean_so_far
                # If this round was invalid, keep the previous state.
                m_b = qa_mask[:, t].to(delta_u.dtype).unsqueeze(-1)
                u_t = m_b * u_t + (1.0 - m_b) * u_prev
                u_list.append(u_t)
                wq_list.append(wq_t)
                wa_list.append(wa_t)
                # report α as 1/(t+1) for diagnostic compatibility
                alpha_list.append(
                    (m_b.squeeze(-1) / (n_seen.squeeze(-1).clamp(min=1.0)))
                )
                u_prev = u_t
        else:
            # v3 §1.2: gated tangent-space accumulation.
            for t in range(T):
                delta_u, wq_t, wa_t = self.encode_qa_increment(
                    q_feats[:, t], a_feats[:, t]
                )
                gate_in = torch.cat([u_prev, delta_u], dim=-1)
                alpha = torch.sigmoid(self.gate(gate_in))         # (B, 1)
                u_new = u_prev + alpha * delta_u
                m = qa_mask[:, t].unsqueeze(-1).to(u_new.dtype)
                u_t = m * u_new + (1.0 - m) * u_prev
                u_list.append(u_t)
                wq_list.append(wq_t)
                wa_list.append(wa_t)
                alpha_list.append(alpha.squeeze(-1))
                u_prev = u_t

        u_chain = torch.stack(u_list, dim=1)                   # (B, T+1, n)
        wq_chain = (torch.stack(wq_list, dim=1)
                    if wq_list else q_feats.new_zeros(B, 0, self.tangent_dim))
        wa_chain = (torch.stack(wa_list, dim=1)
                    if wa_list else q_feats.new_zeros(B, 0, self.tangent_dim))
        alpha_chain = (torch.stack(alpha_list, dim=1)
                       if alpha_list else q_feats.new_zeros(B, 0))

        h_flat = self.geometry.exp_o(u_chain.reshape(B * (T + 1), -1))
        h_chain = h_flat.reshape(B, T + 1, -1)

        v_tan = self.encode_image(image)                       # (B, n)
        v = self.geometry.exp_o(v_tan)

        caption_mask = torch.ones(B, 1, dtype=torch.bool, device=qa_mask.device)
        chain_mask = torch.cat([caption_mask, qa_mask], dim=1)

        return h_chain, v, u_chain, wq_chain, wa_chain, alpha_chain, chain_mask

    # ── helpers used at test time ──
    @torch.no_grad()
    def step_state(
        self,
        u_prev: torch.Tensor,            # (B, n)
        q_feat: torch.Tensor,            # (B, D)
        a_feat: torch.Tensor,            # (B, D)
        *,
        n_prior_rounds: int | None = None,   # used by no_increment mode
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply one v3 §1.2 update; returns (u_new, h_new)."""
        delta_u, _, _ = self.encode_qa_increment(q_feat, a_feat)
        if self.no_increment:
            n = max(int(n_prior_rounds or 0), 0) + 1
            # Match training-time semantics: u_t = u_0 + (1/n)·Σ Δu.
            # Without u_0 handy here, approximate by adding (1/n)·Δu to u_prev
            # which equals the running mean update.
            u_new = u_prev + delta_u / float(n)
        else:
            alpha = torch.sigmoid(self.gate(torch.cat([u_prev, delta_u], dim=-1)))
            u_new = u_prev + alpha * delta_u
        h_new = self.geometry.exp_o(u_new)
        return u_new, h_new

    @torch.no_grad()
    def init_state(self, caption_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u0 = self.encode_caption(caption_feat)
        h0 = self.geometry.exp_o(u0)
        return u0, h0

    @torch.no_grad()
    def project_question_direction(self, q_feat: torch.Tensor) -> torch.Tensor:
        """v3 §2.1: d^(i) = W^q · f_t(q^(i)) ∈ T_o. In merge_qa mode this is
        W_qa(q) — still a "question direction" since the answer feature isn't
        added in. Returns (B, n)."""
        return self.W_q(q_feat) if not self.merge_qa else self.W_qa(q_feat)

    # ── diagnostics ──
    @torch.no_grad()
    def origin_distance(self, x: torch.Tensor) -> torch.Tensor:
        return self.geometry.radial_norm(x)

    @torch.no_grad()
    def radial_norm(self, x: torch.Tensor) -> torch.Tensor:
        return self.geometry.radial_norm(x)

    # ── AdamW param groups ──
    def param_groups(
        self,
        lr_proj: float = 1e-4,
        lr_gate: float = 1e-4,
        lr_curvature: float = 1e-4,
        lr_tau: float = 1e-3,
        weight_decay: float = 0.01,
    ):
        proj_params = list(self.W_c.parameters()) + list(self.W_v.parameters())
        if self.merge_qa:
            proj_params += list(self.W_qa.parameters())
        else:
            proj_params += list(self.W_q.parameters()) + list(self.W_a.parameters())
        groups = [
            {"params": proj_params,
             "lr": lr_proj, "weight_decay": weight_decay},
            {"params": list(self.gate.parameters()),
             "lr": lr_gate, "weight_decay": weight_decay},
            {"params": [self.log_tau],
             "lr": lr_tau, "weight_decay": 0.0},
        ]
        if self.log_curvature is not None:
            groups.append({"params": [self.log_curvature],
                           "lr": lr_curvature, "weight_decay": 0.0})
        return groups
