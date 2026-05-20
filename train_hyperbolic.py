"""
Training entry point for the v3 hyperbolic dialog model
(技术路线--v3.md §1).

Pipeline (v3 §1.2):

    u_0   = W^c · f_t(caption)                       ∈ T_o
    Δu_t  = W^q · f_t(q_t) + W^a · f_t(a_t)          ∈ T_o
    α_t   = σ(MLP([u_{t-1}; Δu_t]))                  scalar gate
    u_t   = u_{t-1} + α_t · Δu_t
    h_t   = exp_o^c(u_t)                             ∈ L^n_c
    v     = exp_o^c(W^v · f_v(image))

Loss (v3 §1.3):

    L = L_align + λ_ent · L_ent + λ_rad · L_rad + λ_orth · L_orth
                               (defaults: λ_ent=0.1, λ_rad=0.3, λ_orth=0.05)

  L_align : angular InfoNCE (Ξ-based) with curriculum w_t = 1+β(T-t)/T
  L_ent   : cone-chain entailment (extends to v)
  L_rad   : radial monotonicity hinge + cap (h_T ≼ v)
  L_orth  : per-turn |cos(W^q f(q), W^a f(a))| decorrelation

Diagnostics: per-turn align acc, ent violation rate, radial mono rate,
batch Hit@k by turn.
"""
from __future__ import annotations

import argparse
import logging
import math
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from data.visdial_dataset import build_precomputed_dataloader
from hyperbolic import (
    HyperbolicV3Model,
    compute_v3_losses,
    lr_lambda_factory,
)


# ══════════════════════════════════════════════════════════════════════
#  BLIP base model loader — bit-identical to new_model.py / encode script
# ══════════════════════════════════════════════════════════════════════
try:
    from transformers import AutoProcessor, BlipForImageTextRetrieval
    _HF_AVAILABLE = True
except Exception:                                         # pragma: no cover
    AutoProcessor = None
    BlipForImageTextRetrieval = object                    # type: ignore
    _HF_AVAILABLE = False


class BlipForRetrieval(BlipForImageTextRetrieval):        # type: ignore[misc]
    """`BlipForImageTextRetrieval` subclass exposing `get_text_features` /
    `get_image_features` that L2-normalize the projected ITC outputs."""

    def get_text_features(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.LongTensor] = None,
        return_dict: Optional[bool] = None,
    ) -> torch.FloatTensor:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        question_embeds = self.text_encoder(
            input_ids=input_ids, attention_mask=attention_mask,
            return_dict=return_dict,
        )
        question_embeds = (
            question_embeds[0] if not return_dict else question_embeds.last_hidden_state
        )
        return F.normalize(self.text_proj(question_embeds[:, 0, :]), dim=-1)

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> torch.FloatTensor:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        output_attentions = (
            output_attentions if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        image_embeds = vision_outputs[0]
        return F.normalize(self.vision_proj(image_embeds[:, 0, :]), dim=-1)


def build_blip_base(blip_cfg: dict, device: torch.device):
    """Loads BLIP-ITM (HF) + optional ChatIR finetune ckpt. Returns
    (model, processor, dialog_encoder, image_embedder)."""
    if not _HF_AVAILABLE:
        raise ImportError(
            "transformers is not available — install it to use the BLIP base "
            "model loader (`pip install transformers`)."
        )
    model_path = blip_cfg.get("model_path")
    if not model_path:
        raise ValueError("blip.model_path must be set in the config.")
    finetuned_path = blip_cfg.get("finetuned_model_path") or None

    print(f"[BLIP] loading base model from: {model_path}")
    model = BlipForRetrieval.from_pretrained(model_path)
    processor = AutoProcessor.from_pretrained(model_path)

    if finetuned_path:
        print(f"[BLIP] applying finetuned checkpoint: {finetuned_path}")
        ckpt = torch.load(finetuned_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        msg = model.load_state_dict(state_dict, strict=False)
        logging.info(f"Load pretrained model with msg: {msg}")
        print(f"  load msg: missing={len(msg.missing_keys)}  "
              f"unexpected={len(msg.unexpected_keys)}")

    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def dialog_encoder(text):
        if isinstance(text, str):
            text = [text]
        inputs = processor(
            text=text, return_tensors="pt", padding=True, truncation=True,
        ).to(model.device)
        return model.get_text_features(**inputs)

    @torch.no_grad()
    def image_encoder(pixel_tensor):
        return model.get_image_features(pixel_values=pixel_tensor)

    return model, processor, dialog_encoder, image_encoder


# ══════════════════════════════════════════════════════════════════════
#  Forward + loss config
# ══════════════════════════════════════════════════════════════════════
def forward_batch(model: HyperbolicV3Model, batch: dict, device: torch.device):
    caption = batch["caption_embs"].to(device, non_blocking=True).float()
    q_feat  = batch["q_embs"].to(device, non_blocking=True).float()
    a_feat  = batch["a_embs"].to(device, non_blocking=True).float()
    image   = batch["image_embs"].to(device, non_blocking=True).float()
    qa_mask = batch["qa_mask"].to(device, non_blocking=True)

    with torch.autocast(device_type=caption.device.type, enabled=False):
        out = model.forward_chain(caption, q_feat, a_feat, image, qa_mask)
    return out + (qa_mask,)


def _weights_from_cfg(loss_cfg: dict) -> dict:
    return {
        "align": float(loss_cfg.get("lambda_align", 1.0)),
        "ent":   float(loss_cfg.get("lambda_ent",   0.1)),
        "rad":   float(loss_cfg.get("lambda_rad",   0.3)),
        "orth":  float(loss_cfg.get("lambda_orth",  0.05)),
    }


# ══════════════════════════════════════════════════════════════════════
#  Per-turn diagnostics
# ══════════════════════════════════════════════════════════════════════
@torch.no_grad()
def angular_recall(h_chain, v, chain_mask, geometry, ks=(1, 5, 10)) -> dict:
    """Per-turn batch-internal Recall@k via −Ξ(h_t, v) (or Euclidean angle
    under the row-7 ablation, via the geometry dispatcher)."""
    B, T1, _ = h_chain.shape
    out: dict = {}
    for t in range(T1):
        valid = chain_mask[:, t]
        if valid.sum() == 0:
            continue
        ang = geometry.pairwise_oxy_angle(h_chain[:, t], v)            # (B, B)
        sims = -ang
        labels = torch.arange(B, device=sims.device)
        ranks = sims.argsort(dim=-1, descending=True)
        idx = valid.nonzero(as_tuple=False).squeeze(-1)
        for k in ks:
            topk = ranks[idx, :k]
            hit = (topk == labels[idx, None]).any(-1).float().mean()
            out[f"R@{k}_t{t}"] = float(hit.item())
    return out


@torch.no_grad()
def radial_curve_v3(h_chain, v, chain_mask, geometry) -> dict:
    """Per-turn mean r(h_t) and r(v); monotonicity rate; cap rate."""
    B, T1, D = h_chain.shape
    r = geometry.radial_norm(h_chain.reshape(-1, D)).reshape(B, T1)
    r_v = geometry.radial_norm(v)
    mask_f = chain_mask.float()
    cnt = mask_f.sum(dim=0).clamp(min=1.0)
    actual = (r * mask_f).sum(dim=0) / cnt                               # (T+1,)

    pair_mask = chain_mask[:, :-1] & chain_mask[:, 1:]
    diffs = r[:, 1:] - r[:, :-1]
    pos = ((diffs > 0).float() * pair_mask.float()).sum()
    pair_n = pair_mask.float().sum().clamp(min=1.0)
    over = ((r > r_v.unsqueeze(1)) & chain_mask).float().sum()
    return {
        "r_actual":    [round(x, 4) for x in actual.cpu().tolist()],
        "r_v_mean":    float(r_v.mean().item()),
        "mono_rate":   float((pos / pair_n).item()),
        "over_v_rate": float((over / mask_f.sum().clamp(min=1.0)).item()),
    }


# ══════════════════════════════════════════════════════════════════════
#  One epoch
# ══════════════════════════════════════════════════════════════════════
class _null_ctx:
    def __enter__(self): return None
    def __exit__(self, *a): return False


def run_one_epoch(
    model: HyperbolicV3Model,
    loader,
    device: torch.device,
    cfg: dict,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None,
    scaler: GradScaler | None,
    *,
    epoch: int,
    global_step: int,
    total_steps: int,
    desc: str,
    train: bool,
    log_every: int = 500,
) -> tuple[Dict[str, float], int]:
    model.train(train)
    loss_cfg = cfg.get("loss", {})
    train_cfg = cfg.get("train", {})
    use_amp = train and train_cfg.get("amp", True)

    weights = _weights_from_cfg(loss_cfg)
    beta_curriculum = float(loss_cfg.get("beta_curriculum", 0.5))
    cone_min_radius = float(loss_cfg.get("cone_min_radius", 0.1))
    rad_margin      = float(loss_cfg.get("rad_margin", 0.05))
    rad_cap_weight  = float(loss_cfg.get("rad_cap_weight", 0.5))

    autocast_ctx = (
        autocast(enabled=use_amp, dtype=torch.bfloat16)
        if use_amp else _null_ctx()
    )

    accum: Dict[str, float] = {}
    n_batches = 0
    pbar = tqdm(loader, desc=desc)

    for batch in pbar:
        with autocast_ctx:
            (h_chain, v, u_chain, wq_chain, wa_chain,
             alpha_chain, chain_mask, qa_mask) = forward_batch(model, batch, device)
            curv = model.curvature
            tau  = model.tau

            loss, metrics = compute_v3_losses(
                h_chain=h_chain, v=v,
                chain_mask=chain_mask, qa_mask=qa_mask,
                wq_chain=wq_chain, wa_chain=wa_chain,
                geometry=model.geometry, tau=tau,
                weights=weights,
                beta_curriculum=beta_curriculum,
                cone_min_radius=cone_min_radius,
                rad_margin=rad_margin,
                rad_cap_weight=rad_cap_weight,
            )

        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()
            global_step += 1

        for k, val in metrics.items():
            if torch.is_tensor(val):
                if val.numel() != 1:
                    continue
                accum[k] = accum.get(k, 0.0) + val.item()
            else:
                accum[k] = accum.get(k, 0.0) + float(val)
        accum["curvature"] = accum.get("curvature", 0.0) + float(curv.item())
        accum["tau_val"]   = accum.get("tau_val",   0.0) + float(tau.item())
        accum["alpha_mean"] = accum.get("alpha_mean", 0.0) + float(alpha_chain.mean().item() if alpha_chain.numel() else 0.0)
        n_batches += 1

        if log_every and train and (global_step % log_every == 0):
            with torch.no_grad():
                rc = radial_curve_v3(h_chain, v, chain_mask, model.geometry)
            tqdm.write(
                f"[ep{epoch} step {global_step}/{total_steps}] "
                f"loss={float(loss):.4f}  c={curv.item():.3f}  τ={tau.item():.3f}  "
                f"α̅={accum['alpha_mean']/n_batches:.2f}  "
                f"mono={rc['mono_rate']:.2f}  over_v={rc['over_v_rate']:.3f}  "
                f"r_v={rc['r_v_mean']:.2f}"
            )

        pbar.set_postfix({
            "loss": f"{float(loss):.4f}",
            "lr":   f"{scheduler.get_last_lr()[0]:.2e}" if scheduler else "-",
        })

    avg = {k: v / max(n_batches, 1) for k, v in accum.items()}
    return avg, global_step


# ══════════════════════════════════════════════════════════════════════
#  Validation
# ══════════════════════════════════════════════════════════════════════
@torch.no_grad()
def evaluate(model: HyperbolicV3Model, loader, device, cfg: dict) -> Dict[str, float]:
    model.eval()
    loss_cfg = cfg.get("loss", {})
    hit_ks = tuple(cfg.get("eval", {}).get("hit_ks", [1, 5, 10]))

    weights = _weights_from_cfg(loss_cfg)
    beta_curriculum = float(loss_cfg.get("beta_curriculum", 0.5))
    cone_min_radius = float(loss_cfg.get("cone_min_radius", 0.1))
    rad_margin      = float(loss_cfg.get("rad_margin", 0.05))
    rad_cap_weight  = float(loss_cfg.get("rad_cap_weight", 0.5))

    accum: Dict[str, float] = {}
    hit_accum: Dict[str, float] = {}
    rc_buf: list[list[float]] = []
    n = 0

    for batch in tqdm(loader, desc="val"):
        (h_chain, v, u_chain, wq_chain, wa_chain,
         alpha_chain, chain_mask, qa_mask) = forward_batch(model, batch, device)
        curv = model.curvature
        tau  = model.tau

        _, metrics = compute_v3_losses(
            h_chain=h_chain, v=v,
            chain_mask=chain_mask, qa_mask=qa_mask,
            wq_chain=wq_chain, wa_chain=wa_chain,
            geometry=model.geometry, tau=tau,
            weights=weights,
            beta_curriculum=beta_curriculum,
            cone_min_radius=cone_min_radius,
            rad_margin=rad_margin,
            rad_cap_weight=rad_cap_weight,
        )
        for k, val in metrics.items():
            if torch.is_tensor(val):
                if val.numel() != 1:
                    continue
                accum[k] = accum.get(k, 0.0) + val.item()
            else:
                accum[k] = accum.get(k, 0.0) + float(val)

        rec = angular_recall(h_chain, v, chain_mask, model.geometry, ks=hit_ks)
        for name, val in rec.items():
            key = name.replace("R@", "Hit@", 1)
            hit_accum[key] = hit_accum.get(key, 0.0) + val

        rc = radial_curve_v3(h_chain, v, chain_mask, model.geometry)
        rc_buf.append(rc["r_actual"])
        n += 1

    out = {k: v / max(n, 1) for k, v in accum.items()}
    out.update({k: v / max(n, 1) for k, v in hit_accum.items()})
    if rc_buf:
        T1 = max(len(x) for x in rc_buf)
        cols = [[] for _ in range(T1)]
        for row in rc_buf:
            for i, x in enumerate(row[:T1]):
                if not math.isnan(x):
                    cols[i].append(x)
        out["_curve_r"] = [round(sum(c) / len(c), 4) if c else float("nan")
                           for c in cols]
    return out


# ══════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════
def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Hyperbolic dialog v3 training (技术路线--v3.md §1)"
    )
    parser.add_argument("--config", type=str, default="configs/hyperbolic.yaml")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    print("Config:\n" + yaml.dump(cfg, default_flow_style=False))

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_cfg = cfg.get("train", {})
    data_cfg  = cfg.get("data",  {})
    optim_cfg = cfg.get("optim", {})
    loss_cfg  = cfg.get("loss",  {})
    blip_cfg  = cfg.get("blip",  {})
    abl_cfg   = cfg.get("ablation", {})

    epochs      = args.epochs or train_cfg.get("epochs", 20)
    batch_size  = train_cfg.get("batch_size", 512)
    num_workers = train_cfg.get("num_workers", 4)
    max_rounds  = data_cfg.get("max_rounds", 10)
    use_amp     = train_cfg.get("amp", True)

    # ── BLIP base (loaded eagerly so on-the-fly encodings stay consistent) ──
    if blip_cfg.get("enabled", False):
        build_blip_base(blip_cfg, device)

    # ── data ──
    train_loader = build_precomputed_dataloader(
        data_dir=data_cfg["train_data_dir"],
        batch_size=batch_size, num_workers=num_workers,
        max_rounds=max_rounds, shuffle=True,
    )
    val_loader = build_precomputed_dataloader(
        data_dir=data_cfg["val_data_dir"],
        batch_size=batch_size, num_workers=num_workers,
        max_rounds=max_rounds, shuffle=False,
    )
    print(f"Train: {len(train_loader.dataset)}  Val: {len(val_loader.dataset)}")

    # ── model (with idea.md ablation flags) ──
    model = HyperbolicV3Model(
        feature_dim=cfg.get("feature_dim", 256),
        tangent_dim=cfg.get("tangent_dim", None),
        curvature_init=cfg.get("curvature_init", 1.0),
        curvature_floor=cfg.get("curvature_floor", 0.1),
        curvature_cap=cfg.get("curvature_cap", 10.0),
        tau_init=cfg.get("tau_init", 0.07),
        gate_hidden=cfg.get("gate_hidden", 256),
        learn_curvature=cfg.get("learn_curvature", True),
        proj_init_gain=cfg.get("proj_init_gain", 0.5),
        # idea.md ablations:
        geometry=abl_cfg.get("geometry", "hyperbolic"),            # row 7
        merge_qa=abl_cfg.get("merge_qa", False),                   # row 6
        no_increment=abl_cfg.get("no_increment", False),           # row 5
        euclidean_aperture=float(abl_cfg.get("euclidean_aperture",
                                             math.pi / 4)),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"HyperbolicV3Model: {n_params:,} parameters  "
          f"[geom={model.geometry_kind}  merge_qa={model.merge_qa}  "
          f"no_increment={model.no_increment}]")

    # ── optimizer ──
    param_groups = model.param_groups(
        lr_proj=optim_cfg.get("lr_proj",          1e-4),
        lr_gate=optim_cfg.get("lr_gate",          1e-4),
        lr_curvature=optim_cfg.get("lr_curvature", 1e-4),
        lr_tau=optim_cfg.get("lr_tau",            1e-3),
        weight_decay=optim_cfg.get("weight_decay", 0.01),
    )
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=tuple(optim_cfg.get("betas", [0.9, 0.98])),
    )

    total_steps = epochs * max(len(train_loader), 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_lambda_factory(
            total_steps,
            warmup_frac=optim_cfg.get("warmup_frac", 0.05),
            min_lr_frac=optim_cfg.get("min_lr_frac", 0.01),
        ),
    )
    scaler = GradScaler(enabled=use_amp)

    # ── resume ──
    global_step, start_epoch = 0, 0
    best_val = math.inf
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        if missing:
            print(f"  resume: missing keys: {missing}")
        if unexpected:
            print(f"  resume: unexpected keys: {unexpected}")
        try:
            optimizer.load_state_dict(ckpt["optim"])
        except (ValueError, KeyError) as e:
            print(f"Could not load optimizer state: {e}; starting fresh.")
        try:
            scheduler.load_state_dict(ckpt["sched"])
        except (ValueError, KeyError) as e:
            print(f"Could not load scheduler state: {e}; starting fresh.")
        scaler.load_state_dict(ckpt.get("scaler", scaler.state_dict()))
        start_epoch = ckpt.get("epoch", 0) + 1
        global_step = ckpt.get("global_step", 0)
        best_val = ckpt.get("best_val", math.inf)
        print(f"Resumed @ epoch {start_epoch} step {global_step}")

    out_dir = train_cfg.get("output_dir", "checkpoints/hyperbolic")
    os.makedirs(out_dir, exist_ok=True)

    # ── training loop ──
    for epoch in range(start_epoch, epochs):
        train_m, global_step = run_one_epoch(
            model, train_loader, device, cfg,
            optimizer, scheduler, scaler,
            epoch=epoch, global_step=global_step, total_steps=total_steps,
            desc=f"Epoch {epoch} [train]", train=True,
            log_every=train_cfg.get("log_every", 500),
        )
        val_m = evaluate(model, val_loader, device, cfg)
        _print_epoch_summary(epoch, train_m, val_m)

        ckpt = {
            "epoch": epoch,
            "global_step": global_step,
            "best_val": best_val,
            "model": model.state_dict(),
            "optim": optimizer.state_dict(),
            "sched": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "config": cfg,
        }
        torch.save(ckpt, os.path.join(out_dir, "latest.pth"))
        if val_m.get("loss", math.inf) < best_val:
            best_val = val_m["loss"]
            ckpt["best_val"] = best_val
            torch.save(ckpt, os.path.join(out_dir, "best.pth"))
            print(f"  -> new best val loss {best_val:.4f}")

    print(f"\nBest val loss: {best_val:.4f}")


def _print_epoch_summary(epoch: int, train_m: dict, val_m: dict) -> None:
    def g(m, k, default=float("nan")):
        return m.get(k, default)

    print(
        f"Epoch {epoch:>3} | "
        f"train loss {g(train_m, 'loss'):.4f} / val loss {g(val_m, 'loss'):.4f} | "
        f"c={g(train_m, 'curvature'):.3f}  τ={g(train_m, 'tau_val'):.3f}  "
        f"α̅={g(train_m, 'alpha_mean'):.2f}"
    )
    parts = []
    for key in ("l_align", "l_ent", "l_rad", "l_orth"):
        if key in train_m:
            parts.append(f"{key}={train_m[key]:.3f}")
    if parts:
        print("  losses: " + "  ".join(parts))
    aux = []
    for key in ("align_acc", "ent_violation_rate", "rad_mono_rate",
                "rad_cap_excess", "orth_cos_abs_mean"):
        if key in train_m:
            aux.append(f"{key}={train_m[key]:.3f}")
    if aux:
        print("  diag:   " + "  ".join(aux))

    if "_curve_r" in val_m:
        line = "  ".join(f"t{i}:{x:.2f}" for i, x in enumerate(val_m["_curve_r"]))
        print("  r(h_t): " + line)

    hits = {k: v for k, v in val_m.items() if k.startswith("Hit@")}
    if hits:
        by_k: Dict[str, list] = {}
        for name, val in hits.items():
            head = name.split("_t", 1)[0]
            by_k.setdefault(head, []).append(val)
        mean_parts = [
            f"{head}={sum(vs) / len(vs):.4f}"
            for head, vs in sorted(by_k.items(), key=lambda kv: int(kv[0].split("@")[1]))
        ]
        print("  val mean-over-turns: " + "  ".join(mean_parts))
        h10 = sorted(
            ((k, v) for k, v in hits.items() if k.startswith("Hit@10_t")),
            key=lambda kv: int(kv[0].split("_t")[1]),
        )
        if h10:
            print("  val Hit@10 by turn: " + "  ".join(f"{k}={v:.3f}" for k, v in h10))


if __name__ == "__main__":
    main()
