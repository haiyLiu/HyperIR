"""
v3 losses — 技术路线--v3.md §1.3.

Four core losses + the loss-aggregator:

  1. L_align   : angle-based bidirectional InfoNCE on Ξ(h_t, v).
  2. L_ent     : chain-wise cone-entailment hinge — Ξ(h_t, h_{t+1}) ≤ ψ(h_t),
                 with h_{T+1} := v (cone chain extends to the image).
  3. L_rad     : radial monotone hinge + cap. r(x) = geometry.radial_norm(x).
  4. L_orth    : soft orthogonality between W^q·f(q) and W^a·f(a) per turn.

idea.md ablation hooks:
  * `geometry`: a `Geometry` object (from hyperbolic.geometry). All
    angle/cone/radius ops go through it, so the Euclidean ablation reuses
    the same loss code with degenerate ops.
  * `beta_curriculum = 0`  → equal-weight align (row 8 ablation).
  * `lambda_* = 0`          → remove L_rad / L_ent / L_orth (row 4 ablations).

Total:
    L = L_align + λ_ent · L_ent + λ_rad · L_rad + λ_orth · L_orth
Defaults: λ_ent = 0.1, λ_rad = 0.3, λ_orth = 0.05.
"""
from __future__ import annotations

from typing import Union

import torch
import torch.nn.functional as F
from torch import Tensor

_EPS = 1e-7
TensorLike = Union[float, Tensor]


# ──────────────────────────────────────────────────────────────────────
#  L_align — angle-based bidirectional InfoNCE on Ξ(h_t, v)
# ──────────────────────────────────────────────────────────────────────
def angular_alignment_loss(
    h_chain: Tensor,        # (B, T+1, D)
    v: Tensor,              # (B, D)
    chain_mask: Tensor,     # (B, T+1) bool
    geometry,
    tau: TensorLike = 0.07,
    beta_curriculum: float = 0.5,
) -> tuple[Tensor, dict]:
    """v3 §1.3 (a): w_t · symmetric InfoNCE on -Ξ(h_t, v)/τ. w_t = 1 +
    β·(T-t)/T (set β=0 to get the equal-weight ablation, idea.md row 8)."""
    B, T1, D = h_chain.shape
    device = h_chain.device
    if not torch.is_tensor(tau):
        tau = h_chain.new_tensor(float(tau))

    T = max(T1 - 1, 1)
    labels = torch.arange(B, device=device)
    loss = h_chain.new_zeros(())
    weight_total = 0.0
    hit_num, hit_den = 0, 0

    for t in range(T1):
        valid = chain_mask[:, t]
        if valid.sum() == 0:
            continue
        h_t = h_chain[:, t]

        ang_tx = geometry.pairwise_oxy_angle(h_t, v)
        ang_im = geometry.pairwise_oxy_angle(v, h_t)
        logits_tx = -ang_tx / tau
        logits_im = -ang_im / tau

        idx = valid.nonzero(as_tuple=False).squeeze(-1)
        loss_tx = F.cross_entropy(logits_tx[idx], labels[idx])
        loss_im = F.cross_entropy(logits_im[:, idx].T, labels[idx])
        w_t = 1.0 + beta_curriculum * (T - t) / max(T, 1)
        loss = loss + w_t * 0.5 * (loss_tx + loss_im)
        weight_total += w_t

        with torch.no_grad():
            pred = logits_tx[idx].argmax(dim=-1)
            hit_num += (pred == labels[idx]).float().sum().item()
            hit_den += idx.numel()

    if weight_total == 0:
        return loss, {"align_acc": 0.0, "tau": float(tau.detach().item())}
    loss = loss / weight_total
    return loss, {
        "align_acc": hit_num / max(hit_den, 1),
        "tau":       float(tau.detach().item()),
    }


# ──────────────────────────────────────────────────────────────────────
#  L_ent — chain entailment cone (extends to v)
# ──────────────────────────────────────────────────────────────────────
def entailment_chain_loss(
    h_chain: Tensor,            # (B, T+1, D)
    v: Tensor,                  # (B, D)
    chain_mask: Tensor,         # (B, T+1) bool
    geometry,
    cone_min_radius: float = 0.1,
) -> tuple[Tensor, dict]:
    """v3 §1.3 (b): hinge max(0, Ξ(h_t, h_{t+1}) - ψ(h_t)), with h_{T+1}:=v."""
    B, T1, D = h_chain.shape
    if T1 < 2:
        z = h_chain.new_zeros(())
        return z, {"ent_violation_rate": 0.0}

    next_h = torch.cat([h_chain[:, 1:], v.unsqueeze(1)], dim=1)
    valid_next = torch.cat([
        chain_mask[:, 1:],
        torch.ones(B, 1, dtype=torch.bool, device=chain_mask.device),
    ], dim=1)
    pair_mask = chain_mask & valid_next
    if pair_mask.sum() == 0:
        z = h_chain.new_zeros(())
        return z, {"ent_violation_rate": 0.0}

    h_a = h_chain.reshape(B * T1, D)
    h_b = next_h.reshape(B * T1, D)
    ang = geometry.oxy_angle(h_a, h_b).reshape(B, T1)
    aper = geometry.half_aperture(h_a, min_radius=cone_min_radius).reshape(B, T1)
    excess = F.relu(ang - aper)
    excess_sq = excess.pow(2) * pair_mask.to(h_chain.dtype)
    n = pair_mask.to(h_chain.dtype).sum().clamp(min=1.0)
    loss = excess_sq.sum() / n
    with torch.no_grad():
        viol = ((excess > 0).float() * pair_mask.float()).sum() / n
    return loss, {"ent_violation_rate": float(viol.item())}


# ──────────────────────────────────────────────────────────────────────
#  L_rad — radial monotonicity + cap
# ──────────────────────────────────────────────────────────────────────
def radial_chain_loss(
    h_chain: Tensor,        # (B, T+1, D)
    v: Tensor,              # (B, D)
    chain_mask: Tensor,     # (B, T+1) bool
    geometry,
    margin: float = 0.05,
    cap_weight: float = 0.5,
) -> tuple[Tensor, dict]:
    """v3 §1.3 (c). Radius is `geometry.radial_norm(x)` so the Euclidean
    ablation collapses this to L2 norm."""
    B, T1, D = h_chain.shape
    r_chain = geometry.radial_norm(h_chain.reshape(-1, D)).reshape(B, T1)
    r_v = geometry.radial_norm(v)

    next_r = torch.cat([r_chain[:, 1:], r_v.unsqueeze(1)], dim=1)
    valid_next = torch.cat([
        chain_mask[:, 1:],
        torch.ones(B, 1, dtype=torch.bool, device=chain_mask.device),
    ], dim=1)
    pair_mask = chain_mask & valid_next
    diffs = r_chain - next_r + float(margin)
    hinge = F.relu(diffs) * pair_mask.to(r_chain.dtype)
    n_mono = pair_mask.to(r_chain.dtype).sum().clamp(min=1.0)
    loss_mono = hinge.sum() / n_mono

    last_idx = chain_mask.long().sum(dim=1) - 1
    last_idx = last_idx.clamp(min=0)
    r_last = r_chain.gather(1, last_idx.unsqueeze(1)).squeeze(1)
    cap_excess = F.relu(r_last - r_v)
    loss_cap = cap_excess.pow(2).mean()

    loss = loss_mono + float(cap_weight) * loss_cap

    with torch.no_grad():
        mono_rate = ((r_chain[:, 1:] - r_chain[:, :-1] > 0).float()
                     * (chain_mask[:, :-1] & chain_mask[:, 1:]).float()).sum()
        denom = (chain_mask[:, :-1] & chain_mask[:, 1:]).float().sum().clamp(min=1.0)
    return loss, {
        "rad_mono_rate":  float((mono_rate / denom).item()),
        "rad_cap_excess": float(cap_excess.mean().item()),
        "r_v_mean":       float(r_v.mean().item()),
        "r_last_mean":    float(r_last.mean().item()),
    }


# ──────────────────────────────────────────────────────────────────────
#  L_orth — q/a projection-direction decorrelation
# ──────────────────────────────────────────────────────────────────────
def qa_orthogonality_loss(
    wq_chain: Tensor,       # (B, T, n)
    wa_chain: Tensor,       # (B, T, n)
    qa_mask: Tensor,        # (B, T) bool
) -> tuple[Tensor, dict]:
    """v3 §1.2 公式. When the model merges W^q == W^a (idea.md row 6),
    wq_chain == W_qa(q) and wa_chain == W_qa(a); the loss is still defined
    but it measures cosine(W_qa(q), W_qa(a)) — a useful diagnostic rather
    than a real decorrelation knob."""
    if qa_mask.numel() == 0 or qa_mask.sum() == 0:
        z = wq_chain.new_zeros(())
        return z, {"orth_cos_abs_mean": 0.0}

    qn = F.normalize(wq_chain, dim=-1)
    an = F.normalize(wa_chain, dim=-1)
    cos = (qn * an).sum(dim=-1).abs()
    cos = cos * qa_mask.to(cos.dtype)
    n = qa_mask.to(cos.dtype).sum().clamp(min=1.0)
    loss = cos.sum() / n
    return loss, {"orth_cos_abs_mean": float(loss.detach().item())}


# ──────────────────────────────────────────────────────────────────────
#  Aggregator
# ──────────────────────────────────────────────────────────────────────
def compute_v3_losses(
    *,
    h_chain: Tensor,
    v: Tensor,
    chain_mask: Tensor,
    qa_mask: Tensor,
    wq_chain: Tensor,
    wa_chain: Tensor,
    geometry,
    tau: TensorLike = 0.07,
    weights: dict | None = None,
    beta_curriculum: float = 0.5,
    cone_min_radius: float = 0.1,
    rad_margin: float = 0.05,
    rad_cap_weight: float = 0.5,
) -> tuple[Tensor, dict]:
    """v3 §1.3 (d) combined loss. `geometry` is a `Geometry` object."""
    weights = weights or {}
    lam_align = float(weights.get("align", 1.0))
    lam_ent   = float(weights.get("ent",   0.1))
    lam_rad   = float(weights.get("rad",   0.3))
    lam_orth  = float(weights.get("orth",  0.05))

    metrics: dict = {}
    total = h_chain.new_zeros(())

    if lam_align > 0:
        la, m = angular_alignment_loss(
            h_chain, v, chain_mask, geometry,
            tau=tau, beta_curriculum=beta_curriculum,
        )
        total = total + lam_align * la
        metrics["l_align"] = la.detach()
        metrics.update(m)

    if lam_ent > 0:
        le, m = entailment_chain_loss(
            h_chain, v, chain_mask, geometry, cone_min_radius=cone_min_radius,
        )
        total = total + lam_ent * le
        metrics["l_ent"] = le.detach()
        metrics.update(m)

    if lam_rad > 0:
        lr, m = radial_chain_loss(
            h_chain, v, chain_mask, geometry,
            margin=rad_margin, cap_weight=rad_cap_weight,
        )
        total = total + lam_rad * lr
        metrics["l_rad"] = lr.detach()
        metrics.update(m)

    if lam_orth > 0 and wq_chain.numel() > 0:
        lo, m = qa_orthogonality_loss(wq_chain, wa_chain, qa_mask)
        total = total + lam_orth * lo
        metrics["l_orth"] = lo.detach()
        metrics.update(m)

    metrics["loss"] = total.detach()
    return total, metrics
