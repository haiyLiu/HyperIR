"""
Losses for the hyperbolic projector — idea.md §4 + dir-conv 修复方案.

Six losses (entailment optional, partial off by default), all computed in float32:

  1. L_contr     bidirectional InfoNCE in hyperbolic distance, averaged over
                 chain positions t = 0..T:
                     logits_ij = -d_L(h_t_i, v_j) / τ
                 (positive pair on the diagonal).

  2. L_rad-step  per-turn radial MSE against the saturating target curve
                 (idea.md §4):
                     r_t* = r_v · (1 - exp(-α t / T))         α = 3
                 averaged over valid chain positions t = 0..T.

  3. L_rad-img   image-radius anchor:
                     (r_v - rv_target)^2                     default 3.0

  4. L_rad-cap   upper-bound hinge — every chain radius stays below r_v:
                     mean_t  max(0, r_t - r_v)^2

  5. L_ent       (optional) entailment cone: h_t lies inside the cone of
                 h_{t+1} along the dialogue chain:
                     mean_t  max(0, oxy_angle(h_t, h_{t+1}) - half_aper(h_t))

  6. L_dir-conv  方向单调收敛 (idea.md 修复方案):
                     θ_t = ∠(direction(h_t), direction(v))
                     mean_t  max(0, θ_{t+1} - θ_t + margin)        margin = 0.05
                 强制 h_t 的方向沿对话链单调向 v 靠拢.

  7. L_partial   (auxiliary, kept for backward compatibility) MSE between
                 question-only radius r̂_t and full-QA radius r_t.detach().
                 Default weight 0; set lambda_partial > 0 to activate.

Total (idea.md 修复后默认权重):
    L = L_contr + 0.3·L_rad-step + 0.3·L_rad-img + 0.3·L_rad-cap
              + 0.05·L_ent + 0.5·L_dir-conv

All functions are mask-aware: padded chain positions contribute 0 to numerator
and denominator.  Each returns (loss_tensor, metrics_dict) for logging.
"""
from __future__ import annotations

from typing import Union

import torch
import torch.nn.functional as F
from torch import Tensor

from .lorentz_ops import (
    half_aperture,
    log_map0,
    origin_distance,
    oxy_angle,
    pairwise_dist,
)

_EPS = 1e-6
TensorLike = Union[float, Tensor]


# ──────────────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────────────
def _t_frac_vector(T1: int, device, dtype) -> Tensor:
    """Position fractions [0/T, 1/T, ..., T/T]  (length T1 = T+1, T = T1-1)."""
    T = max(T1 - 1, 1)
    return torch.arange(T1, device=device, dtype=dtype) / T


# ──────────────────────────────────────────────────────────────────────
#  L_contr — bidirectional InfoNCE on hyperbolic distance
# ──────────────────────────────────────────────────────────────────────
def contrastive_loss(
    h_chain: Tensor,        # (B, T+1, D)
    v: Tensor,              # (B, D)
    chain_mask: Tensor,     # (B, T+1) bool
    curv: Tensor,
    tau: TensorLike = 0.07,
) -> tuple[Tensor, dict]:
    """Bidirectional InfoNCE averaged over chain positions."""
    B, T1, D = h_chain.shape
    device = h_chain.device
    labels = torch.arange(B, device=device)

    if not torch.is_tensor(tau):
        tau = h_chain.new_tensor(float(tau))

    loss = h_chain.new_zeros(())
    n_used = 0
    hit_num = 0
    hit_den = 0

    for t in range(T1):
        valid = chain_mask[:, t]
        if valid.sum() == 0:
            continue
        h_t = h_chain[:, t]
        d_tx = pairwise_dist(h_t, v,  curv=curv)            # (B, B)
        d_im = pairwise_dist(v,  h_t, curv=curv)
        logits_tx = -d_tx / tau
        logits_im = -d_im / tau

        idx = valid.nonzero(as_tuple=False).squeeze(-1)
        loss_tx = F.cross_entropy(logits_tx[idx], labels[idx])
        loss_im = F.cross_entropy(logits_im[:, idx].T, labels[idx])
        loss = loss + 0.5 * (loss_tx + loss_im)
        n_used += 1

        with torch.no_grad():
            pred = logits_tx[idx].argmax(dim=-1)
            hit_num += (pred == labels[idx]).float().sum().item()
            hit_den += idx.numel()

    if n_used == 0:
        return loss, {"contr_acc": 0.0, "tau": float(tau.detach().item())}
    loss = loss / n_used
    return loss, {
        "contr_acc": hit_num / max(hit_den, 1),
        "tau":       float(tau.detach().item()),
    }


# ──────────────────────────────────────────────────────────────────────
#  L_rad-step — per-turn radial MSE against r_t* = r_v (1 - e^{-α t/T})
# ──────────────────────────────────────────────────────────────────────
def radial_step_loss(
    r_chain: Tensor,            # (B, T+1)
    chain_mask: Tensor,         # (B, T+1) bool
    r_v: Tensor,                # () scalar — model.r_image
    alpha: float = 3.0,
) -> tuple[Tensor, dict]:
    """`mean_{t,b ∈ valid} (r_t - r_v.detach() · (1 - exp(-α t/T)))^2`."""
    B, T1 = r_chain.shape
    if T1 == 0:
        z = r_chain.new_zeros(())
        return z, {"rad_step_mse": 0.0}

    device, dtype = r_chain.device, r_chain.dtype
    t_frac = _t_frac_vector(T1, device, dtype)                          # (T+1,)
    target_curve = r_v.detach() * (1.0 - torch.exp(-alpha * t_frac))    # (T+1,)
    target = target_curve.unsqueeze(0).expand(B, T1)                    # (B, T+1)

    diff_sq = (r_chain - target).pow(2) * chain_mask.to(dtype)
    n = chain_mask.to(dtype).sum().clamp(min=1.0)
    loss = diff_sq.sum() / n
    return loss, {"rad_step_mse": float(loss.detach().item())}


# ──────────────────────────────────────────────────────────────────────
#  L_rad-img — image-radius anchor
# ──────────────────────────────────────────────────────────────────────
def radial_image_loss(
    r_v: Tensor, rv_target: float = 3.0,
) -> tuple[Tensor, dict]:
    loss = (r_v - float(rv_target)).pow(2)
    return loss, {"r_v_value": float(r_v.detach().item())}


# ──────────────────────────────────────────────────────────────────────
#  L_rad-cap — radial upper bound (every r_t ≤ r_v)
# ──────────────────────────────────────────────────────────────────────
def radial_cap_loss(
    r_chain: Tensor,             # (B, T+1)
    chain_mask: Tensor,          # (B, T+1)
    r_v: Tensor,
) -> tuple[Tensor, dict]:
    """`mean_{t,b ∈ valid}  max(0, r_t - r_v)^2`."""
    over = F.relu(r_chain - r_v).pow(2) * chain_mask.to(r_chain.dtype)
    n = chain_mask.to(r_chain.dtype).sum().clamp(min=1.0)
    loss = over.sum() / n
    with torch.no_grad():
        max_over = ((r_chain - r_v) * chain_mask.to(r_chain.dtype)).max().item()
    return loss, {"rad_cap_max_over": max_over}


# ──────────────────────────────────────────────────────────────────────
#  L_ent — entailment cone along the dialogue chain (optional)
# ──────────────────────────────────────────────────────────────────────
def entailment_loss(
    h_chain: Tensor,            # (B, T+1, D)
    chain_mask: Tensor,         # (B, T+1) bool
    curv: Tensor,
) -> tuple[Tensor, dict]:
    """`mean_{t,b}  max(0, oxy_angle(h_t, h_{t+1}) - half_aperture(h_t))` over
    consecutive valid pairs of the chain."""
    B, T1, D = h_chain.shape
    if T1 < 2:
        z = h_chain.new_zeros(())
        return z, {"ent_violation": 0.0}

    pair_mask = chain_mask[:, :-1] & chain_mask[:, 1:]              # (B, T)
    if pair_mask.sum() == 0:
        z = h_chain.new_zeros(())
        return z, {"ent_violation": 0.0}

    h_a = h_chain[:, :-1].reshape(-1, D)
    h_b = h_chain[:, 1:].reshape(-1, D)
    angle = oxy_angle(h_a, h_b, curv=curv)
    aper = half_aperture(h_a, curv=curv)
    excess = F.relu(angle - aper).reshape(B, T1 - 1)
    excess_sq = excess.pow(2) * pair_mask.to(h_chain.dtype)
    n = pair_mask.to(h_chain.dtype).sum().clamp(min=1.0)
    loss = excess_sq.sum() / n
    with torch.no_grad():
        viol_rate = ((excess > 0).float() * pair_mask.float()).sum() / n
    return loss, {"ent_violation": float(viol_rate.item())}


# ──────────────────────────────────────────────────────────────────────
#  L_dir-conv — direction of h_t monotonically converges to direction of v
# ──────────────────────────────────────────────────────────────────────
def directional_convergence_loss(
    h_chain: Tensor,            # (B, T+1, D)
    v: Tensor,                  # (B, D)
    chain_mask: Tensor,         # (B, T+1) bool
    curv: Tensor,
    margin: float = 0.05,
) -> tuple[Tensor, dict]:
    """idea.md 修复方案: 强制 h_t 的双曲方向随 t 单调收敛到 v 的方向.

        θ_t = ∠(direction(h_t), direction(v))
        L_dir-conv = (1/T) Σ_{t=0..T-1}  max(0, θ_{t+1} - θ_t + margin)

    direction 通过 log_map0 投回原点切空间后归一化得到 (对于 h_t = exp_map0(d·r),
    log_map0(h_t) 与 d 同向, 归一化后即恢复原方向).
    """
    B, T1, D = h_chain.shape
    if T1 < 2:
        z = h_chain.new_zeros(())
        return z, {"theta_mean": 0.0, "dir_violation_rate": 0.0}

    log_h = log_map0(h_chain.reshape(-1, D), curv=curv).reshape(B, T1, D)
    dir_h = F.normalize(log_h, dim=-1)                                  # (B, T+1, D)
    dir_v = F.normalize(log_map0(v, curv=curv), dim=-1)                 # (B, D)

    cos_t = (dir_h * dir_v.unsqueeze(1)).sum(dim=-1)                    # (B, T+1)
    cos_t = cos_t.clamp(min=-1 + 1e-7, max=1 - 1e-7)
    theta = torch.acos(cos_t)                                           # (B, T+1)

    pair_mask = chain_mask[:, :-1] & chain_mask[:, 1:]                  # (B, T)
    diffs = theta[:, 1:] - theta[:, :-1] + float(margin)                # (B, T)
    hinge = F.relu(diffs) * pair_mask.to(theta.dtype)
    n = pair_mask.to(theta.dtype).sum().clamp(min=1.0)
    loss = hinge.sum() / n

    with torch.no_grad():
        valid = chain_mask.to(theta.dtype)
        theta_mean = (theta * valid).sum() / valid.sum().clamp(min=1.0)
        # how often θ_{t+1} ≥ θ_t (direction failed to improve)
        viol = ((theta[:, 1:] - theta[:, :-1] >= 0).float()
                * pair_mask.float()).sum() / n
    return loss, {
        "theta_mean":         float(theta_mean.item()),
        "dir_violation_rate": float(viol.item()),
    }


# ──────────────────────────────────────────────────────────────────────
#  L_partial — kept for backward compatibility (default weight 0)
# ──────────────────────────────────────────────────────────────────────
def partial_radius_loss(
    r_partial: Tensor,           # (B, T)
    r_chain: Tensor,             # (B, T+1)
    qa_mask: Tensor,             # (B, T)
) -> tuple[Tensor, dict]:
    """`(1/N) Σ_t (r̂_t^partial - r_t^full.detach())^2` over valid QA turns."""
    if r_partial.numel() == 0 or qa_mask.numel() == 0:
        z = r_partial.new_zeros(())
        return z, {"partial_mse": 0.0}
    target = r_chain[:, 1:].detach()
    diff_sq = (r_partial - target).pow(2) * qa_mask.to(r_partial.dtype)
    n = qa_mask.to(r_partial.dtype).sum().clamp(min=1.0)
    loss = diff_sq.sum() / n
    return loss, {"partial_mse": float(loss.detach().item())}


# ──────────────────────────────────────────────────────────────────────
#  Aggregation
# ──────────────────────────────────────────────────────────────────────
def compute_all_losses(
    h_chain: Tensor,
    v: Tensor,
    chain_mask: Tensor,
    curv: Tensor,
    *,
    r_chain: Tensor,
    r_v: Tensor,
    weights: dict,
    tau: TensorLike = 0.07,
    rad_alpha: float = 3.0,
    rv_target: float = 3.0,
    dir_conv_margin: float = 0.05,
    r_partial: Tensor | None = None,
    qa_mask: Tensor | None = None,
) -> tuple[Tensor, dict]:
    """Combine the idea.md §4 losses + the dir-conv fix.

    `weights` keys (idea.md 修复后默认):
        contr     1.0
        rad_step  0.3   (was 0.5; idea.md 推荐 3 给方向损失让路)
        rad_img   0.3
        rad_cap   0.3
        ent       0.05  (was 0.1; idea.md 推荐 2 减半)
        dir_conv  0.5   (NEW — idea.md 修复方案)
        partial   0.0   (auxiliary; off by default)
    Pass 0 to skip a term entirely.  L_partial is also skipped automatically
    if `r_partial` is None.
    """
    metrics: dict = {}
    lam_contr    = float(weights.get("contr",    1.0))
    lam_rstep    = float(weights.get("rad_step", 0.3))
    lam_rimg     = float(weights.get("rad_img",  0.3))
    lam_rcap     = float(weights.get("rad_cap",  0.3))
    lam_ent      = float(weights.get("ent",      0.05))
    lam_dir_conv = float(weights.get("dir_conv", 0.5))
    lam_partial  = float(weights.get("partial",  0.0))

    total = h_chain.new_zeros(())

    if lam_contr > 0:
        lc, m = contrastive_loss(h_chain, v, chain_mask, curv, tau=tau)
        total = total + lam_contr * lc
        metrics["l_contr"] = lc.detach()
        metrics.update(m)

    if lam_rstep > 0:
        ls, m = radial_step_loss(r_chain, chain_mask, r_v, alpha=rad_alpha)
        total = total + lam_rstep * ls
        metrics["l_rad_step"] = ls.detach()
        metrics.update(m)

    if lam_rimg > 0:
        li, m = radial_image_loss(r_v, rv_target=rv_target)
        total = total + lam_rimg * li
        metrics["l_rad_img"] = li.detach()
        metrics.update(m)

    if lam_rcap > 0:
        lcap, m = radial_cap_loss(r_chain, chain_mask, r_v)
        total = total + lam_rcap * lcap
        metrics["l_rad_cap"] = lcap.detach()
        metrics.update(m)

    if lam_ent > 0:
        le, m = entailment_loss(h_chain, chain_mask, curv)
        total = total + lam_ent * le
        metrics["l_ent"] = le.detach()
        metrics.update(m)

    if lam_dir_conv > 0:
        ld, m = directional_convergence_loss(
            h_chain, v, chain_mask, curv, margin=dir_conv_margin,
        )
        total = total + lam_dir_conv * ld
        metrics["l_dir_conv"] = ld.detach()
        metrics.update(m)

    if lam_partial > 0 and r_partial is not None and qa_mask is not None:
        lp, m = partial_radius_loss(r_partial, r_chain, qa_mask)
        total = total + lam_partial * lp
        metrics["l_partial"] = lp.detach()
        metrics.update(m)

    metrics["loss"] = total.detach()
    return total, metrics
