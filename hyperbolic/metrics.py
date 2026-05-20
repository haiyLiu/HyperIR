"""
Diagnostic metrics for the "径向预测器输入解耦" pipeline (idea.md §7).

All functions are `@torch.no_grad` and return plain Python floats / lists / dicts
so they can be logged without touching the autograd graph.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import Tensor

from .lorentz_ops import origin_distance, pairwise_dist


@torch.no_grad()
def radius_stats(
    h_chain: Tensor, v: Tensor, mask: Tensor, curv: Tensor,
    probe_turns: Iterable[int] = (0, 3, 7, 10),
) -> dict:
    """Mean radius at a few probe turns + at the image."""
    B, T, D = h_chain.shape
    r_all = origin_distance(h_chain.reshape(-1, D), curv=curv).reshape(B, T)
    r_v = origin_distance(v, curv=curv)

    out: dict = {}
    for t in probe_turns:
        if t >= T:
            continue
        valid = mask[:, t]
        if valid.sum() == 0:
            continue
        out[f"r_h{t}"] = r_all[valid, t].mean().item()
    out["r_v"] = r_v.mean().item()
    return out


@torch.no_grad()
def radial_progress(h_chain: Tensor, mask: Tensor, curv: Tensor) -> float:
    """Mean Δr_t = r(h_{t+1}) - r(h_t).  Should be positive."""
    B, T, D = h_chain.shape
    r = origin_distance(h_chain.reshape(-1, D), curv=curv).reshape(B, T)
    valid = mask[:, :-1] & mask[:, 1:]
    deltas = (r[:, 1:] - r[:, :-1])[valid]
    return deltas.mean().item() if deltas.numel() else 0.0


@torch.no_grad()
def radial_curve(
    r_chain: Tensor, mask: Tensor, r_v: Tensor, alpha: float = 3.0,
) -> dict:
    """idea.md §7 监控 1/2/3:
       * actual r_t per turn (mean over valid samples)
       * target  r_t* = r_v · (1 - exp(-α t/T))
       * abs deviation
       * monotonicity rate (fraction of (b,t) pairs with r_{t+1} > r_t)
       * cap rate (fraction with r_t > r_v)
    """
    B, T1 = r_chain.shape
    if T1 == 0:
        return {}
    device, dtype = r_chain.device, torch.float32
    T = max(T1 - 1, 1)
    t_frac = torch.arange(T1, device=device, dtype=dtype) / T
    target = r_v.detach().to(dtype) * (1.0 - torch.exp(-alpha * t_frac))   # (T+1,)

    mask_f = mask.to(dtype)
    cnt = mask_f.sum(dim=0).clamp(min=1.0)
    actual = (r_chain.to(dtype) * mask_f).sum(dim=0) / cnt                  # (T+1,)
    deviation = (actual - target).abs()

    # monotonicity along consecutive valid pairs
    pair_mask = mask[:, :-1] & mask[:, 1:]
    diffs = r_chain[:, 1:] - r_chain[:, :-1]
    pos = ((diffs > 0).float() * pair_mask.float()).sum()
    pos_total = pair_mask.float().sum().clamp(min=1.0)
    monotonic_rate = (pos / pos_total).item()

    # cap rate: how often r_t > r_v
    over = ((r_chain > r_v) & mask).float().sum()
    over_rate = (over / mask.float().sum().clamp(min=1.0)).item()

    return {
        "actual": [round(x, 4) for x in actual.cpu().tolist()],
        "target": [round(x, 4) for x in target.cpu().tolist()],
        "deviation_max": deviation.max().item(),
        "deviation_mean": deviation.mean().item(),
        "monotonic_rate": monotonic_rate,
        "over_rv_rate": over_rate,
    }


@torch.no_grad()
def hyperbolic_distance_curve(
    h_chain: Tensor, v: Tensor, mask: Tensor, curv: Tensor,
) -> list:
    """Mean d_L(h_t, v_self) per chain position — should decrease with t
    (idea.md §7 监控 4)."""
    B, T1, D = h_chain.shape
    out = []
    for t in range(T1):
        valid = mask[:, t]
        if valid.sum() == 0:
            out.append(float("nan"))
            continue
        h_t = h_chain[valid, t]
        v_t = v[valid]
        # pairwise → take diagonal
        d = pairwise_dist(h_t, v_t, curv=curv).diagonal()
        out.append(round(d.mean().item(), 4))
    return out


@torch.no_grad()
def retrieval_recall(
    h_chain: Tensor, v: Tensor, mask: Tensor, curv: Tensor,
    ks: Iterable[int] = (1, 5, 10),
) -> dict:
    """Per-turn batch-internal Recall@k via -d_L(h_t, v) (idea.md §7 监控 5)."""
    B, T, _ = h_chain.shape
    out: dict = {}
    for t in range(T):
        valid = mask[:, t]
        if valid.sum() == 0:
            continue
        d = pairwise_dist(h_chain[:, t], v, curv=curv)
        sims = -d
        labels = torch.arange(B, device=sims.device)
        ranks = sims.argsort(dim=-1, descending=True)
        valid_idx = valid.nonzero(as_tuple=False).squeeze(-1)
        for k in ks:
            topk = ranks[valid_idx, :k]
            hit = (topk == labels[valid_idx, None]).any(-1).float().mean()
            out[f"R@{k}_t{t}"] = hit.item()
    return out
