"""
Stage-2 (test-time) pipeline for the v3 hyperbolic dialog model
(技术路线--v3.md §2).

Key v3 design (§2.0):
    Test-time scoring uses ONLY:
      * current dialog state h_t,
      * candidate question text embedding d^(i) = W^q · f_t(q^(i)),
      * candidate image embeddings {v_j}.

    NO MLLM forward per candidate. The MLLM is only called ONCE per turn —
    on the chosen q_{t+1} — to get the real answer a_{t+1}, after which we
    update h_{t+1} via the v3 §1.2 increment.

Scoring (per candidate q^(i)):

    Sub-cone score (§2.2):
        SubCone_{h_t}^(i) = { x : Ξ(h_t, x) ≤ ψ(h_t)
                              AND ∠(log_{h_t}(x), tilde d_{h_t}^{(i)}) ≤ ρ }
        π^(i)            = Σ_{v_j ∈ C_t^eff} ω_j · 1[v_j ∈ SubCone_{h_t}^(i)]
        score_cone(q_i)  = 1 - 2·|π^(i) - 0.5|   (二分均匀偏好, 越大越好)

    Busemann alignment score (§2.3):
        score_buse(q_i)  = ⟨d^(i)_space, ξ_t_space⟩ / ‖d^(i)_space‖
        (simplified per v3 §2.3 Step 2; ξ_t estimated from C_t)

    Combined (§2.4):
        score(q_i)       = score_cone(q_i) + μ_t · score_buse(q_i)
        μ_t              = μ_0 · exp(-κ · t / T)
        q_{t+1}          = argmax_i score(q_i)

Dynamic candidate set C_t (§2.5):
    Layer 1: hyperbolic-distance softmax → p_j
    Layer 2: top-η nucleus           → C_t^(p)
    Layer 3: Busemann-depth bound    → K_t^upper = K_max · exp(-γ · D_t / D_ref)
    |C_t|   = max(K_min, min(|C_t^(p)|, K_t^upper))
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
from collections import defaultdict
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from hyperbolic import HyperbolicV3Model
# Note: the selector now dispatches all geometric ops through
# `model.geometry`, so this file no longer needs the bare lorentz_v3
# helpers directly — the Euclidean ablation reuses the same code path via
# `EuclideanGeometry`.


# ══════════════════════════════════════════════════════════════════════
#  BLIP base loader (matches train_hyperbolic.py exactly)
# ══════════════════════════════════════════════════════════════════════
try:
    from transformers import AutoProcessor, BlipForImageTextRetrieval
    _HF_AVAILABLE = True
except Exception:                                         # pragma: no cover
    AutoProcessor = None
    BlipForImageTextRetrieval = object                    # type: ignore
    _HF_AVAILABLE = False


class BlipForRetrieval(BlipForImageTextRetrieval):        # type: ignore[misc]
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


def build_blip_base(blip_model_path: str, device: torch.device,
                    blip_finetuned_path: str | None = None):
    if not _HF_AVAILABLE:
        raise ImportError(
            "transformers is not available — install it to use the BLIP base "
            "model loader (`pip install transformers`)."
        )
    print(f"[BLIP] loading base model from: {blip_model_path}")
    model = BlipForRetrieval.from_pretrained(blip_model_path)
    processor = AutoProcessor.from_pretrained(blip_model_path)

    if blip_finetuned_path:
        print(f"[BLIP] applying finetuned checkpoint: {blip_finetuned_path}")
        ckpt = torch.load(blip_finetuned_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        msg = model.load_state_dict(state_dict, strict=False)
        logging.info(f"Load pretrained model with msg: {msg}")
        print(f"  load msg: missing={len(msg.missing_keys)}  "
              f"unexpected={len(msg.unexpected_keys)}")

    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def text_fn(texts):
        if isinstance(texts, str):
            texts = [texts]
        inputs = processor(
            text=list(texts), return_tensors="pt",
            padding=True, truncation=True,
        ).to(model.device)
        return model.get_text_features(**inputs)

    @torch.no_grad()
    def image_fn(pixel_tensor):
        return model.get_image_features(pixel_values=pixel_tensor)

    def preprocess(pil_image):
        return processor(images=pil_image, return_tensors="pt")["pixel_values"].squeeze(0)

    return text_fn, image_fn, preprocess


# ══════════════════════════════════════════════════════════════════════
#  v3 model loading
# ══════════════════════════════════════════════════════════════════════
def load_hyp_model(ckpt_path: str, device: torch.device) -> HyperbolicV3Model:
    ckpt = torch.load(ckpt_path, map_location=device)
    ck_cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    abl_cfg = ck_cfg.get("ablation", {}) if isinstance(ck_cfg, dict) else {}
    model = HyperbolicV3Model(
        feature_dim=ck_cfg.get("feature_dim", 256),
        tangent_dim=ck_cfg.get("tangent_dim", None),
        curvature_init=ck_cfg.get("curvature_init", 1.0),
        curvature_floor=ck_cfg.get("curvature_floor", 0.1),
        curvature_cap=ck_cfg.get("curvature_cap", 10.0),
        tau_init=ck_cfg.get("tau_init", 0.07),
        gate_hidden=ck_cfg.get("gate_hidden", 256),
        learn_curvature=ck_cfg.get("learn_curvature", True),
        proj_init_gain=ck_cfg.get("proj_init_gain", 0.5),
        # idea.md ablations — read from the ckpt's stored config so that an
        # ablation ckpt automatically rebuilds with the right flags.
        geometry=abl_cfg.get("geometry", "hyperbolic"),
        merge_qa=abl_cfg.get("merge_qa", False),
        no_increment=abl_cfg.get("no_increment", False),
        euclidean_aperture=float(abl_cfg.get("euclidean_aperture",
                                             math.pi / 4)),
    ).to(device).eval()
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[load] missing={len(missing)}  unexpected={len(unexpected)}")
    print(f"[HyperbolicV3Model] loaded: {ckpt_path}")
    print(f"  c={model.curvature.item():.4f}  τ={model.tau.item():.4f}  "
          f"geom={model.geometry_kind}  merge_qa={model.merge_qa}  "
          f"no_increment={model.no_increment}")
    return model


# ══════════════════════════════════════════════════════════════════════
#  Text templates (match training)
# ══════════════════════════════════════════════════════════════════════
def format_qa_pair(q: str, a: str) -> tuple[str, str]:
    """Return (q_string, a_string) with the same templates as the training
    encoder (`embed_VisDial_dataset.py`)."""
    q_clean = (q or "").strip().rstrip("?")
    a_clean = (a or "").strip().rstrip(".")
    return f"question: {q_clean}?", f"answer: {a_clean}."


def format_question_only(q: str) -> str:
    q_clean = (q or "").strip().rstrip("?").rstrip(".")
    return f"question: {q_clean}?"


def split_round_text(text: str) -> tuple[str, str]:
    """Split a "<q>? <a>" round string into (q, a). Tolerant of missing "?"."""
    s = (text or "").strip()
    if "?" in s:
        q, a = s.split("?", 1)
    else:
        q, a = s, ""
    return q.strip(), a.strip()


# ══════════════════════════════════════════════════════════════════════
#  Dialog state — uses v3 §1.2 increments
# ══════════════════════════════════════════════════════════════════════
@torch.no_grad()
def init_dialog_state(model: HyperbolicV3Model, blip_text_fn,
                      caption: str, device):
    """u_0 = W^c · f_t(caption), h_0 = exp_o(u_0).
    Returns (u_0, h_0, t=0)."""
    cap_feat = blip_text_fn([caption]).float()                 # (1, D)
    u0, h0 = model.init_state(cap_feat)
    return u0, h0, 0


@torch.no_grad()
def step_dialog_state(model: HyperbolicV3Model, blip_text_fn,
                      q_text: str, a_text: str,
                      u_prev: torch.Tensor, t_prev: int):
    """One v3 §1.2 update. Returns (u_t, h_t, t)."""
    q_str, a_str = format_qa_pair(q_text, a_text)
    q_feat = blip_text_fn([q_str]).float()                     # (1, D)
    a_feat = blip_text_fn([a_str]).float()                     # (1, D)
    u_new, h_new = model.step_state(u_prev, q_feat, a_feat)
    return u_new, h_new, t_prev + 1


@torch.no_grad()
def encode_question_probe(model: HyperbolicV3Model, blip_text_fn,
                          question: str) -> torch.Tensor:
    """v3 §2.1: d^(i) = W^q · f_t(q^(i)) ∈ T_o. Returns (n,)."""
    q_str = format_question_only(question)
    f_q = blip_text_fn([q_str]).float()                        # (1, D)
    d_i = model.project_question_direction(f_q)                # (1, n)
    return d_i.squeeze(0)


# ══════════════════════════════════════════════════════════════════════
#  Gallery embedding (Lorentz v + raw BLIP cache)
# ══════════════════════════════════════════════════════════════════════
@torch.no_grad()
def embed_gallery(blip_image_fn, preprocess, model: HyperbolicV3Model,
                  gallery_paths, image_dir: str,
                  device: torch.device, batch_size: int = 128,
                  save_path: str = "checkpoints/test/gallery_v3.pt"):
    print(f"\nEmbedding gallery (v3, geom={model.geometry_kind}): "
          f"{len(gallery_paths)} images ...")
    blip_list, hyp_list, names = [], [], []

    fallback_shape = None
    for start in tqdm(range(0, len(gallery_paths), batch_size),
                      desc="Gallery embedding"):
        end = min(start + batch_size, len(gallery_paths))
        pixels, batch_names = [], []
        for p in gallery_paths[start:end]:
            full = os.path.join(image_dir, p)
            try:
                px = preprocess(Image.open(full).convert("RGB"))
                if fallback_shape is None:
                    fallback_shape = tuple(px.shape)
                pixels.append(px)
            except Exception:
                pixels.append(torch.zeros(*(fallback_shape or (3, 384, 384))))
            batch_names.append(p)
        pt = torch.stack(pixels).to(device)
        feat = blip_image_fn(pt).float()                       # (bs, D)
        v_tan = model.encode_image(feat)                       # (bs, n)
        v = model.geometry.exp_o(v_tan).float()                # (bs, n)
        blip_list.append(feat.cpu())
        hyp_list.append(v.cpu())
        names.extend(batch_names)

    data = {
        "blip_embeddings": torch.cat(blip_list, dim=0),
        "hyp_v":           torch.cat(hyp_list, dim=0),
        "filenames":       names,
        "curv":            float(model.curvature.item()),
        "geometry":        model.geometry_kind,
    }
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    torch.save(data, save_path)
    print(f"Gallery saved: {save_path}  hyp_v={data['hyp_v'].shape}  "
          f"c={data['curv']:.3f}  geom={data['geometry']}")
    return data


def load_gallery(path: str) -> dict:
    data = torch.load(path, map_location="cpu")
    print(f"Loaded gallery: {path}  N={data['hyp_v'].shape[0]}")
    return data


# ══════════════════════════════════════════════════════════════════════
#  Retrieval helpers
# ══════════════════════════════════════════════════════════════════════
@torch.no_grad()
def rank_and_dists(h: torch.Tensor, gallery_v: torch.Tensor,
                   geometry, target_idx: int):
    """Distance-based ranking that goes through `geometry.pairwise_dist`, so
    the Euclidean ablation uses Euclidean L2 ranking automatically."""
    dists = geometry.pairwise_dist(h, gallery_v).squeeze(0)
    rank = (dists < dists[target_idx]).sum().item() + 1
    return rank, dists


def compute_hits_at_k(rank_per_turn, n_queries, hitting_recall=10):
    turns = sorted(rank_per_turn.keys())
    first_hit = np.full(n_queries, np.inf)
    for t in turns:
        ranks = np.array(rank_per_turn[t])
        for qi, r in enumerate(ranks):
            if r <= hitting_recall and first_hit[qi] == np.inf:
                first_hit[qi] = t
    return [(first_hit <= t).sum() / n_queries * 100 for t in turns]


# ══════════════════════════════════════════════════════════════════════
#  v3 question selector — sub-cone + Busemann
# ══════════════════════════════════════════════════════════════════════
class V3QuestionSelector:
    """v3 §2 selector + idea.md ablation hooks.

    Ablation knobs (idea.md):
        signal      : "cone" | "buse" | "both"  (row 1)
        mu_mode     : "decay" | "const"         (row 2)
        rho_mode    : "adaptive" | "fixed"      (row 3)
        rho_fixed   : ρ in radians when rho_mode=="fixed"
        kt_mode     : "adaptive" | "fixed" | "kmeans" | "uniform"
                      — image candidate set construction.
                      "adaptive" runs the v3 §2.5 3-layer construction;
                      "fixed"    skips Layer-2/3 and takes the top-`kt_fixed`
                                 gallery items by Layer-1 hyperbolic-distance
                                 softmax;
                      "kmeans"   clusters the gallery into `kt_fixed` groups
                                 and picks the gallery item closest to each
                                 centroid as a representative candidate
                                 (precomputed once, reused every turn);
                      "uniform"  uniformly samples `kt_fixed` gallery items
                                 as candidates each turn (independent of h_t).
        kt_fixed    : |C_t| when kt_mode is fixed / kmeans / uniform.
        kt_seed     : RNG seed for the kmeans/uniform candidate constructions.
        q_select    : "score" | "random"        — question selection rule.
                      "score" uses sub-cone + Busemann (default v3 §2.4);
                      "random" uniformly samples one of the k candidates
                      (sanity baseline showing the selector matters).
        use_mllm_lookahead : per-candidate MLLM-simulated answer + h_{t+1}^(i)
                             baseline (row 9). When True the selector calls
                             `human_fn(image_path, q^(i), dialog_history)` for
                             each candidate to obtain a simulated answer; the
                             score functions then operate on h_{t+1}^(i)
                             instead of h_t.
    """

    def __init__(self, model: HyperbolicV3Model, blip_text_fn,
                 gallery_v: torch.Tensor,
                 device: torch.device,
                 *,
                 k_max: int = 200,
                 k_min: int = 5,
                 gamma: float = 1.0,
                 d_ref: Optional[float] = None,
                 eta: float = 0.95,
                 tau: float = 0.5,
                 cone_min_radius: float = 0.1,
                 rho_frac: float = 0.5,
                 mu0: float = 1.0,
                 kappa_decay: float = 1.5,
                 T_total: int = 10,
                 frechet_threshold: int = 50,
                 # ── ablation knobs (idea.md) ──
                 signal: str = "both",
                 mu_mode: str = "decay",
                 rho_mode: str = "adaptive",
                 rho_fixed: float = math.pi / 4,
                 kt_mode: str = "adaptive",
                 kt_fixed: int = 50,
                 kt_seed: Optional[int] = None,
                 q_select: str = "score",
                 q_select_seed: Optional[int] = None,
                 use_mllm_lookahead: bool = False,
                 lookahead_fn=None):
        self.model = model
        self.blip_text = blip_text_fn
        self.gallery_v = gallery_v
        self.device = device
        self.k_max = int(k_max)
        self.k_min = max(int(k_min), 2)
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.tau_softmax = float(tau)
        self.cone_min_radius = float(cone_min_radius)
        self.rho_frac = float(rho_frac)
        self.mu0 = float(mu0)
        self.kappa_decay = float(kappa_decay)
        self.T_total = max(int(T_total), 1)
        self.frechet_threshold = int(frechet_threshold)
        self.geometry = model.geometry
        self.curv = model.curvature

        # ablation flags
        self.signal = str(signal).lower()
        assert self.signal in {"cone", "buse", "both"}, \
            f"signal must be cone/buse/both, got {self.signal!r}"
        self.mu_mode = str(mu_mode).lower()
        assert self.mu_mode in {"decay", "const"}, \
            f"mu_mode must be decay/const, got {self.mu_mode!r}"
        self.rho_mode = str(rho_mode).lower()
        assert self.rho_mode in {"adaptive", "fixed"}, \
            f"rho_mode must be adaptive/fixed, got {self.rho_mode!r}"
        self.rho_fixed = float(rho_fixed)
        self.kt_mode = str(kt_mode).lower()
        assert self.kt_mode in {"adaptive", "fixed", "kmeans", "uniform"}, \
            (f"kt_mode must be adaptive/fixed/kmeans/uniform, "
             f"got {self.kt_mode!r}")
        self.kt_fixed = max(int(kt_fixed), 2)
        self.kt_seed = kt_seed
        # Dedicated torch generator for the "uniform" ablation (kept on CPU
        # for portability — sampled indices are moved to self.device).
        self._kt_gen = torch.Generator()
        if kt_seed is not None:
            self._kt_gen.manual_seed(int(kt_seed))
        # Lazily-built k-means representative indices (kt_mode='kmeans').
        self._kmeans_rep_idx: Optional[torch.Tensor] = None
        self.q_select = str(q_select).lower()
        assert self.q_select in {"score", "random"}, \
            f"q_select must be score/random, got {self.q_select!r}"
        # Dedicated RNG so the ablation is reproducible without disturbing
        # global torch/np seeds used elsewhere.
        self._q_rng = random.Random(q_select_seed)
        self.use_mllm_lookahead = bool(use_mllm_lookahead)
        # `lookahead_fn(q_text) -> a_text` injected from the outer loop
        # because the selector itself doesn't know about the target image.
        self.lookahead_fn = lookahead_fn

        # Default d_ref: median r(v) over the gallery (per v3 §2.5).
        if d_ref is None:
            with torch.no_grad():
                r_all = self.geometry.radial_norm(gallery_v)
                self.d_ref = float(r_all.median().item())
        else:
            self.d_ref = float(d_ref)

    # ── Layer-1+2: distance softmax → top-η nucleus ──
    @torch.no_grad()
    def _initial_candidate_set(self, h_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d_all = self.geometry.pairwise_dist(h_t, self.gallery_v).squeeze(0)
        p = torch.softmax(-d_all / max(self.tau_softmax, 1e-3), dim=0)
        sorted_p, sorted_idx = p.sort(descending=True)
        cumsum = sorted_p.cumsum(dim=0)
        nucleus_size = int((cumsum < self.eta).sum().item()) + 1
        nucleus_size = max(self.k_min, min(nucleus_size, self.gallery_v.shape[0]))
        keep_idx = sorted_idx[:nucleus_size]
        keep_p = sorted_p[:nucleus_size]
        keep_p = keep_p / keep_p.sum().clamp(min=1e-8)
        return keep_idx, keep_p

    # ── Estimate boundary direction ξ_t (§2.3 Step 1) ──
    @torch.no_grad()
    def _estimate_xi(self, h_t: torch.Tensor, c_idx: torch.Tensor,
                     p: torch.Tensor) -> torch.Tensor:
        """Return ξ_t_space — a (D,) unit space direction. ξ_time = 1/√c."""
        v_cand = self.gallery_v[c_idx]                               # (K, D)
        if c_idx.numel() > self.frechet_threshold:
            # Early stage: top-1 candidate's space direction
            top1 = v_cand[0]
            return F.normalize(top1, dim=-1)
        # Late stage: weighted Fréchet mean direction in T_{h_t}
        # bar_u = Σ w_j log_{h_t}(v_j); back-project; take its space dir.
        h_t_b = h_t.expand_as(v_cand).contiguous()
        log_v = self.geometry.log_x(h_t_b, v_cand)                    # (K, D)
        bar_u = (p.unsqueeze(-1) * log_v).sum(dim=0)                 # (D,)
        # Project bar_u back to manifold via exp at h_t — but we only need
        # the direction in space, so we use a closed-form approximation:
        # the resulting bar_v has space ≈ h_t_space + bar_u (at first order).
        bar_v = h_t.squeeze(0) + bar_u
        return F.normalize(bar_v, dim=-1)

    # ── Layer 3: Busemann depth → K_t^upper ──
    @torch.no_grad()
    def _layer3_cap(self, h_t: torch.Tensor, xi_space: torch.Tensor) -> int:
        xi_time, xi_sp = self.geometry.boundary_from_direction(xi_space.unsqueeze(0))
        B_h = self.geometry.busemann(h_t, xi_time.squeeze(0), xi_sp.squeeze(0))
        D_t = -float(B_h.item())                                      # depth, larger is deeper
        k_upper_raw = self.k_max * math.exp(-self.gamma * max(D_t, 0.0)
                                            / max(self.d_ref, 1e-3))
        return int(max(self.k_min, min(self.k_max, round(k_upper_raw))))

    # ── Layer-1 only: top-K by hyperbolic-distance softmax (fixed mode) ──
    @torch.no_grad()
    def _fixed_candidate_set(self, h_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Ablation: bypass Layers 2 & 3 and just keep the top-`kt_fixed`
        gallery items ranked by hyperbolic-distance softmax probability."""
        d_all = self.geometry.pairwise_dist(h_t, self.gallery_v).squeeze(0)
        p = torch.softmax(-d_all / max(self.tau_softmax, 1e-3), dim=0)
        k_t = min(self.kt_fixed, self.gallery_v.shape[0])
        sorted_p, sorted_idx = p.sort(descending=True)
        keep_idx = sorted_idx[:k_t]
        keep_p = sorted_p[:k_t]
        keep_p = keep_p / keep_p.sum().clamp(min=1e-8)
        return keep_idx, keep_p

    # ── Ablation: k-means representative candidate set ──
    @torch.no_grad()
    def _build_kmeans_representatives(self) -> torch.Tensor:
        """Cluster the gallery into `kt_fixed` groups and return the index of
        the gallery item closest to each centroid. Computed once, cached on
        the selector. Clustering is performed in the embedding space the
        gallery is already in (Lorentz-space coords for the hyperbolic model,
        Euclidean for the Euclidean ablation) using sklearn's KMeans — this
        is a representativeness heuristic for the ablation baseline, not a
        geometry-aware k-means.
        """
        try:
            from sklearn.cluster import KMeans
        except ImportError as e:                              # pragma: no cover
            raise ImportError(
                "kt_mode='kmeans' requires scikit-learn. "
                "Install with `pip install scikit-learn`."
            ) from e
        N = self.gallery_v.shape[0]
        K = min(self.kt_fixed, N)
        feats = self.gallery_v.detach().cpu().numpy()
        km = KMeans(
            n_clusters=K,
            n_init=10,
            random_state=self.kt_seed if self.kt_seed is not None else 0,
        ).fit(feats)
        labels = km.labels_
        centroids = km.cluster_centers_
        rep_idx: list[int] = []
        for j in range(K):
            mask = labels == j
            if not mask.any():
                continue
            cluster_indices = np.where(mask)[0]
            diff = feats[cluster_indices] - centroids[j:j + 1]
            d2 = (diff ** 2).sum(axis=-1)
            rep_idx.append(int(cluster_indices[int(d2.argmin())]))
        return torch.tensor(rep_idx, dtype=torch.long,
                            device=self.gallery_v.device)

    @torch.no_grad()
    def _kmeans_candidate_set(self, h_t: torch.Tensor
                              ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ablation: k-means representatives. Cluster the gallery into
        `kt_fixed` groups (once, cached), then return the closest sample to
        each centroid as the candidate set. ω is a softmax over the per-turn
        hyperbolic distance to h_t (so weighting still tracks dialog state)."""
        if self._kmeans_rep_idx is None:
            self._kmeans_rep_idx = self._build_kmeans_representatives()
        ct_idx = self._kmeans_rep_idx
        v_cand = self.gallery_v[ct_idx]
        d_sel = self.geometry.pairwise_dist(h_t, v_cand).squeeze(0)
        p = torch.softmax(-d_sel / max(self.tau_softmax, 1e-3), dim=0)
        p = p / p.sum().clamp(min=1e-8)
        return ct_idx, p

    # ── Ablation: uniform random sampling of |C_t|=kt_fixed candidates ──
    @torch.no_grad()
    def _uniform_candidate_set(self, h_t: torch.Tensor
                               ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ablation: uniform sampling. Each turn we draw `kt_fixed` gallery
        indices uniformly at random (without replacement) — independent of
        h_t. ω is a softmax over the per-turn hyperbolic distance to h_t."""
        N = self.gallery_v.shape[0]
        K = min(self.kt_fixed, N)
        perm = torch.randperm(N, generator=self._kt_gen)[:K]
        ct_idx = perm.to(self.gallery_v.device)
        v_cand = self.gallery_v[ct_idx]
        d_sel = self.geometry.pairwise_dist(h_t, v_cand).squeeze(0)
        p = torch.softmax(-d_sel / max(self.tau_softmax, 1e-3), dim=0)
        p = p / p.sum().clamp(min=1e-8)
        return ct_idx, p

    # ── Build C_t (3-layer adaptive or fixed) and ξ_t together ──
    @torch.no_grad()
    def build_candidate_set(self, h_t: torch.Tensor):
        if self.kt_mode in {"fixed", "kmeans", "uniform"}:
            # Ablation paths: |C_t| is fixed by construction. ξ_t is still
            # estimated from the selected candidates (matches the adaptive
            # path's signature).
            if self.kt_mode == "fixed":
                ct_idx, omega = self._fixed_candidate_set(h_t)
            elif self.kt_mode == "kmeans":
                ct_idx, omega = self._kmeans_candidate_set(h_t)
            else:  # uniform
                ct_idx, omega = self._uniform_candidate_set(h_t)
            xi_space = self._estimate_xi(h_t, ct_idx, omega)
            diag = {
                "k0":      int(ct_idx.numel()),
                "k_upper": int(self.kt_fixed),
                "k_t":     int(ct_idx.numel()),
                "d_ref":   self.d_ref,
                "kt_mode": self.kt_mode,
            }
            return ct_idx, omega, xi_space, diag

        c0_idx, c0_p = self._initial_candidate_set(h_t)               # (K0,), (K0,)
        xi_space = self._estimate_xi(h_t, c0_idx, c0_p)               # (D,)
        k_upper = self._layer3_cap(h_t, xi_space)
        k_t = max(self.k_min, min(c0_idx.numel(), k_upper))
        ct_idx = c0_idx[:k_t]
        omega = c0_p[:k_t]
        omega = omega / omega.sum().clamp(min=1e-8)

        diag = {
            "k0":          int(c0_idx.numel()),
            "k_upper":     int(k_upper),
            "k_t":         int(k_t),
            "d_ref":       self.d_ref,
            "kt_mode":     "adaptive",
        }
        return ct_idx, omega, xi_space, diag

    # ── Sub-cone score (§2.2) ──
    @torch.no_grad()
    def _score_cone(self, h_t: torch.Tensor, d_probe: torch.Tensor,
                    ct_idx: torch.Tensor, omega: torch.Tensor) -> tuple[float, dict]:
        """Compute score_cone(q) = 1 - 2·|π - 0.5|.

        π = Σ ω_j · 1[v_j ∈ SubCone^(i)] over C_t^eff (in-cone candidates).
        ρ depends on `self.rho_mode`: "adaptive" → ρ = rho_frac · ψ(h_t)
        (v3 §2.2 default); "fixed" → ρ = self.rho_fixed (idea.md row 3).
        """
        v_cand = self.gallery_v[ct_idx]                               # (K, D)
        K = v_cand.shape[0]
        if K == 0:
            return 0.0, {"k_eff": 0, "pi": float("nan")}

        # ψ(h_t)
        psi = self.geometry.half_aperture(h_t, min_radius=self.cone_min_radius)
        psi_v = float(psi.item())
        # ρ: adaptive vs fixed (idea.md row 3 ablation).
        if self.rho_mode == "fixed":
            rho = self.rho_fixed
        else:
            rho = self.rho_frac * psi_v if psi_v > 1e-3 else math.pi / 4

        # Ξ(h_t, v_j) for all candidates
        xi_h_v = self.geometry.pairwise_oxy_angle(h_t, v_cand).squeeze(0)  # (K,)
        in_cone = xi_h_v <= psi_v
        if in_cone.sum().item() == 0:
            return 0.0, {"k_eff": 0, "pi": float("nan")}

        # Parallel-transport d_probe (at origin) to T_{h_t}.
        d_probe_b = d_probe.unsqueeze(0)                              # (1, D)
        d_at_h = self.geometry.parallel_transport_o_to_x(d_probe_b, h_t).squeeze(0)

        # log_{h_t}(v_j) for all candidates (degenerates to (v - h_t) in Euclidean)
        h_t_b = h_t.expand(K, -1).contiguous()
        log_v = self.geometry.log_x(h_t_b, v_cand)                    # (K, D)

        cos = F.cosine_similarity(log_v, d_at_h.unsqueeze(0).expand_as(log_v),
                                  dim=-1)
        cos = cos.clamp(min=-1 + 1e-6, max=1 - 1e-6)
        ang_to_probe = torch.acos(cos)
        in_subcone = (in_cone & (ang_to_probe <= rho))

        omega_eff = (omega * in_cone.float())
        Z = omega_eff.sum().clamp(min=1e-8)
        pi = float(((omega_eff * in_subcone.float()).sum() / Z).item())
        score = 1.0 - 2.0 * abs(pi - 0.5)
        return score, {
            "k_eff":   int(in_cone.sum().item()),
            "k_sub":   int(in_subcone.sum().item()),
            "pi":      pi,
            "psi":     psi_v,
            "rho":     rho,
        }

    # ── Busemann alignment score (§2.3 Step 2 simplified) ──
    @torch.no_grad()
    def _score_buse(self, d_probe: torch.Tensor,
                    xi_space: torch.Tensor) -> float:
        d_norm = d_probe.norm().clamp(min=1e-8)
        return float((d_probe * xi_space).sum().item() / float(d_norm.item()))

    # ── μ_t schedule (idea.md row 2: decay vs const) ──
    def mu_t(self, t: int) -> float:
        if self.mu_mode == "const":
            return self.mu0
        return self.mu0 * math.exp(-self.kappa_decay * t / max(self.T_total, 1))

    # ── Main entry ──
    @torch.no_grad()
    def select(self, h_t: torch.Tensor, t: int,
               candidate_questions: list[str],
               *,
               u_t: torch.Tensor | None = None,
               dialog_history: list[str] | None = None):
        """Returns (best_idx, info).

        idea.md ablation row 9 (MLLM lookahead) is enabled when
        `self.use_mllm_lookahead=True`. Then for every candidate q^(i) we
        ask `self.lookahead_fn(q^(i))` for a simulated answer a^(i), apply
        the v3 §1.2 update to obtain h_{t+1}^(i), and score *that* against
        C_t / ξ_t (computed at h_t). u_t and dialog_history must be passed
        in for the lookahead path; ignored otherwise.
        """
        info: dict = {"turn": int(t), "n_candidates": len(candidate_questions),
                      "signal": self.signal, "mu_mode": self.mu_mode,
                      "rho_mode": self.rho_mode,
                      "kt_mode": self.kt_mode,
                      "kt_fixed": self.kt_fixed,
                      "q_select": self.q_select,
                      "use_mllm_lookahead": self.use_mllm_lookahead}
        if not candidate_questions:
            info["error"] = "no candidate questions"
            return -1, info

        # Random-question ablation: bypass C_t construction + scoring entirely
        # and uniformly sample one of the k candidates.
        if self.q_select == "random":
            best = self._q_rng.randrange(len(candidate_questions))
            info["fallback"] = "random question selection"
            return best, info

        ct_idx, omega, xi_space, ct_diag = self.build_candidate_set(h_t)
        info.update(ct_diag)
        if ct_idx.numel() < 2:
            info["fallback"] = "C_t<2, pick Q0"
            return 0, info

        mu = self.mu_t(t)
        info["mu_t"] = mu

        scores_cone = []
        scores_buse = []
        cone_diags = []
        simulated_answers = []

        for q in candidate_questions:
            d_probe = encode_question_probe(self.model, self.blip_text, q
                                            ).to(self.device)        # (n,)
            if self.use_mllm_lookahead:
                # idea.md row 9: simulate one MLLM call per candidate to
                # build h_{t+1}^(i), then score on h_{t+1}^(i) ⊕ ξ_t (ξ_t is
                # frozen at h_t so we still need only one ξ_t estimate).
                if self.lookahead_fn is None or u_t is None:
                    raise RuntimeError(
                        "use_mllm_lookahead=True requires `lookahead_fn` and "
                        "`u_t` to be provided to select()."
                    )
                a_text = self.lookahead_fn(q)
                simulated_answers.append(a_text)
                q_str, a_str = format_qa_pair(q, a_text)
                q_feat = self.blip_text([q_str]).float()
                a_feat = self.blip_text([a_str]).float()
                _u_next, h_next = self.model.step_state(u_t, q_feat, a_feat)
                sc, dc = self._score_cone(h_next, d_probe, ct_idx, omega)
                sb = self._score_buse(d_probe, xi_space)
            else:
                sc, dc = self._score_cone(h_t, d_probe, ct_idx, omega)
                sb = self._score_buse(d_probe, xi_space)
            scores_cone.append(sc)
            scores_buse.append(sb)
            cone_diags.append(dc)

        s_cone = torch.tensor(scores_cone)
        s_buse = torch.tensor(scores_buse)

        # idea.md row 1: signal ablation.
        if self.signal == "cone":
            final = s_cone
        elif self.signal == "buse":
            final = s_buse
        else:
            final = s_cone + mu * s_buse
        best = int(final.argmax().item())

        info.update({
            "score_cone":  scores_cone,
            "score_buse":  scores_buse,
            "score_final": final.tolist(),
            "cone_diags":  cone_diags,
        })
        if simulated_answers:
            info["simulated_answers"] = simulated_answers
        return best, info


# ══════════════════════════════════════════════════════════════════════
#  LLM agents (questioner + human answerer) — unchanged interface
# ══════════════════════════════════════════════════════════════════════
def build_analyzer(cfg: dict):
    from Multi_LLMTool import MultiModalAnalyzer, ModelConfig
    mc = ModelConfig(
        api_key=cfg.get("api_key", "EMPTY"),
        api_base=cfg.get("api_base", "http://localhost:8000/v1"),
        model_name=cfg.get("model_name", "Qwen2-72B-Instruct"),
    )
    return MultiModalAnalyzer(config=mc)


def questioner_generate(analyzer, dialog_history, k: int = 5):
    """Questioner only sees the dialogue history; produces k candidate Qs."""
    hist = "\n".join(
        [f"[Caption]: {dialog_history[0]}"]
        + [f"[Round {i}]: {t}" for i, t in enumerate(dialog_history[1:], 1)]
    )
    system_prompt = (
        "You are a questioner in an interactive image retrieval task. "
        "You CANNOT see the target image. Based on the dialogue history, ask "
        "visual-attribute questions (color / shape / count / scene / action / "
        "material / position) that are NOT already covered.\n"
        f"Generate EXACTLY {k} diverse candidate questions, one per line. "
        "Do NOT repeat facts already known. Each question must target a "
        "different visual aspect.\n"
        "Respond in English only."
    )
    user_prompt = (
        f"Dialogue history:\n{hist}\n\n"
        f"Generate exactly {k} short questions, one per line, no numbering."
    )
    try:
        resp = analyzer.client.chat.completions.create(
            model=analyzer.config.model_name,
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user",   "content": user_prompt}],
            timeout=120,
        )
        raw = resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"  Questioner API error: {e}")
        return ["What else can you tell me about the image?"] * k

    lines = [l.strip().lstrip("0123456789.-) ")
             for l in raw.split("\n") if l.strip()]
    questions = [q for q in lines if len(q) > 3]
    if len(questions) < k:
        questions += ["Can you describe more details?"] * (k - len(questions))
    return questions[:k]


def human_answer(analyzer, image_path: str, question: str,
                 dialog_history, max_words: int = 20):
    hist = "\n".join(
        [f"[Caption]: {dialog_history[0]}"]
        + [f"[Round {i}]: {t}" for i, t in enumerate(dialog_history[1:], 1)]
    )
    system_prompt = (
        "You are answering questions about an image you can see. "
        "Give SHORT, factual answers (1-10 words). Only describe what you see. "
        "Respond in English only, without complete sentences."
    )
    user_prompt = (
        f"Dialogue so far:\n{hist}\n\nQuestion: {question}\n"
        f"Answer concisely (1-10 words):"
    )
    success, result = analyzer.analyze_image(
        image_path=image_path, system_prompt=system_prompt,
        user_prompt=user_prompt,
    )
    if success and result:
        ans = result.strip().split("\n")[0].strip()
        words = ans.split()
        return " ".join(words[:max_words]) if len(words) > max_words else ans
    return "not sure"


# ══════════════════════════════════════════════════════════════════════
#  Interactive retrieval test (LLM questioner + MLLM answerer)
# ══════════════════════════════════════════════════════════════════════
@torch.no_grad()
def run_interactive_test(
    model: HyperbolicV3Model, blip_text_fn, gallery_data, test_data, image_dir,
    device, *, max_rounds=10, k_candidates=5, num_samples=None,
    selector_cfg=None, llm_cfg=None,
):
    selector_cfg = selector_cfg or {}
    print("\n" + "=" * 72)
    print("Interactive Retrieval Test — v3 §2 (sub-cone + Busemann)")
    print(f"  max_rounds={max_rounds}  k_candidates={k_candidates}")
    print(f"  selector_cfg={selector_cfg}")
    print("=" * 72)

    gallery_v = gallery_data["hyp_v"].to(device)
    filenames = gallery_data["filenames"]

    selector = V3QuestionSelector(
        model=model, blip_text_fn=blip_text_fn,
        gallery_v=gallery_v, device=device,
        T_total=max_rounds,
        **{k: v for k, v in selector_cfg.items() if v is not None},
    )

    questioner = build_analyzer(llm_cfg or {})
    human = build_analyzer(llm_cfg or {})

    samples = test_data[:num_samples] if num_samples else test_data
    final_ranks, rank_curves = [], []
    r_per_turn = defaultdict(list)
    d_per_turn = defaultdict(list)

    for si, sample in enumerate(samples):
        target = sample["img"]
        gt_dialog = sample["dialog"]
        try:
            tgt_idx = filenames.index(target)
        except ValueError:
            print(f"  [Sample {si}] {target} not in gallery, skip.")
            continue

        caption = gt_dialog[0]
        dialog_history = [caption]
        full_img = os.path.join(image_dir, target)

        u_t, h_t, turn = init_dialog_state(model, blip_text_fn, caption, device)
        rank_t, dists = rank_and_dists(h_t, gallery_v, model.geometry, tgt_idx)
        rank_curve = [rank_t]
        r_per_turn[0].append(
            model.geometry.radial_norm(h_t.squeeze(0)).item())
        d_per_turn[0].append(float(dists[tgt_idx].item()))

        print(f"\n── Sample {si} ── img={target}")
        print(f"  Caption: {caption}")
        print(f"  Init rank: {rank_t}/{len(filenames)}  "
              f"r(h_0)={r_per_turn[0][-1]:.3f}  d(h_0,v)={d_per_turn[0][-1]:.3f}")

        for ri in range(max_rounds):
            if rank_t == 1:
                print(f"  [Round {ri}] Rank=1, done.")
                break

            cands = questioner_generate(questioner, dialog_history, k=k_candidates)
            print(f"  [Round {ri + 1}] Candidates:")
            for qi, q in enumerate(cands):
                print(f"    Q{qi}: \"{q}\"")

            # idea.md row 9: when MLLM lookahead is on, the selector calls
            # this closure once per candidate. Closure captures the current
            # dialog history + image path so the answer matches the inner
            # turn loop.
            def _lookahead(q_text: str,
                           _hist=list(dialog_history),
                           _img=full_img):
                return human_answer(human, _img, q_text, _hist)

            selector.lookahead_fn = _lookahead
            best_i, info = selector.select(
                h_t, turn, cands,
                u_t=u_t, dialog_history=dialog_history,
            )
            q_star = cands[best_i]
            sc = info.get("score_cone", [])
            sb = info.get("score_buse", [])
            sf = info.get("score_final", [])
            print(f"  → C_t: |C_t|={info.get('k_t', '?')}  "
                  f"k_upper={info.get('k_upper', '?')}  "
                  f"k0={info.get('k0', '?')}  μ_t={info.get('mu_t', float('nan')):.3f}")
            if sf:
                print("  → scores [final/cone/buse]: " + "  ".join(
                    f"Q{i}:{sf[i]:+.3f}/{sc[i]:.3f}/{sb[i]:+.3f}"
                    for i in range(len(sf))
                ))
            print(f"  → Best: Q{best_i} \"{q_star}\"")

            ans = human_answer(human, full_img, q_star, dialog_history)
            print(f"  → Human answer: \"{ans}\"")

            dialog_history.append(f"{q_star} {ans}")
            u_t, h_t, turn = step_dialog_state(
                model, blip_text_fn, q_star, ans, u_t, turn)

            rank_t, dists = rank_and_dists(h_t, gallery_v, model.geometry, tgt_idx)
            rank_curve.append(rank_t)
            r_now = model.geometry.radial_norm(h_t.squeeze(0)).item()
            d_now = float(dists[tgt_idx].item())
            r_per_turn[ri + 1].append(r_now)
            d_per_turn[ri + 1].append(d_now)
            print(f"  → rank: {rank_t}  r(h_t)={r_now:.3f}  d(h_t,v)={d_now:.3f}")

        final_ranks.append(rank_t)
        rank_curves.append(rank_curve)

    # ── summary ──
    print("\n" + "=" * 72)
    print("Summary")
    print("=" * 72)
    if not final_ranks:
        return
    ranks = np.array(final_ranks)
    n = len(ranks)
    print(f"  Samples={n}  mean_final_rank={ranks.mean():.2f}  "
          f"median={np.median(ranks):.1f}")
    for k in [1, 5, 10, 50, 100]:
        print(f"  R@{k}: {(ranks <= k).mean() * 100:.2f}%")
    print(f"  MRR: {(1.0 / ranks).mean():.4f}")

    rpt = defaultdict(list)
    for c in rank_curves:
        for t, r in enumerate(c):
            rpt[t].append(r)
    for K in [1, 5, 10]:
        hits = compute_hits_at_k(rpt, n, hitting_recall=K)
        print(f"\n  ===== Hits@{K} (first hitting time) =====")
        for ti, t in enumerate(sorted(rpt.keys())):
            if ti < len(hits):
                print(f"\t Round {t}: {round(hits[ti], 2)}%")

    return {"final_ranks": final_ranks, "rank_curves": rank_curves,
            "r_per_turn": dict(r_per_turn),
            "d_per_turn": dict(d_per_turn)}


# ══════════════════════════════════════════════════════════════════════
#  Offline evaluation (GT dialog, no LLM)
# ══════════════════════════════════════════════════════════════════════
@torch.no_grad()
def run_offline_eval(model: HyperbolicV3Model, blip_text_fn, gallery_data,
                     test_data, device, num_samples=None):
    print("\n" + "=" * 72)
    print("Offline evaluation — GT dialog via v3 increments")
    print("=" * 72)
    gallery_v = gallery_data["hyp_v"].to(device)
    filenames = gallery_data["filenames"]
    geom = model.geometry

    samples = test_data[:num_samples] if num_samples else test_data
    rpt = defaultdict(list)
    r_per_turn = defaultdict(list)
    d_per_turn = defaultdict(list)

    for sample in tqdm(samples, desc="Offline eval"):
        target = sample["img"]
        gt = sample["dialog"]
        try:
            tgt_idx = filenames.index(target)
        except ValueError:
            continue

        u_t, h_t, turn = init_dialog_state(model, blip_text_fn, gt[0], device)
        rank_t, dists = rank_and_dists(h_t, gallery_v, geom, tgt_idx)
        rpt[0].append(rank_t)
        r_per_turn[0].append(geom.radial_norm(h_t.squeeze(0)).item())
        d_per_turn[0].append(float(dists[tgt_idx].item()))

        for t in range(1, len(gt)):
            q_text, a_text = split_round_text(gt[t])
            u_t, h_t, turn = step_dialog_state(
                model, blip_text_fn, q_text, a_text, u_t, turn)
            rank_t, dists = rank_and_dists(h_t, gallery_v, geom, tgt_idx)
            rpt[t].append(rank_t)
            r_per_turn[t].append(geom.radial_norm(h_t.squeeze(0)).item())
            d_per_turn[t].append(float(dists[tgt_idx].item()))

    print(f"\n  {'Turn':>4}  {'med':>7}  {'mean':>8}  "
          f"{'R@1':>7}  {'R@5':>7}  {'R@10':>7}  "
          f"{'mean_r(h)':>10}  {'mean_d(h,v)':>12}")
    print("  " + "-" * 82)
    for t in sorted(rpt.keys()):
        ranks = np.array(rpt[t])
        rhs = np.array(r_per_turn[t])
        dhv = np.array(d_per_turn[t])
        r1 = (ranks <= 1).mean() * 100
        r5 = (ranks <= 5).mean() * 100
        r10 = (ranks <= 10).mean() * 100
        print(f"  {t:>4}  {np.median(ranks):>7.0f}  {ranks.mean():>8.1f}  "
              f"{r1:>6.1f}%  {r5:>6.1f}%  {r10:>6.1f}%  "
              f"{rhs.mean():>10.3f}  {dhv.mean():>12.3f}")

    n_q = len(rpt[0]) if 0 in rpt else 0
    if n_q > 0:
        for K in [1, 5, 10]:
            hits = compute_hits_at_k(rpt, n_q, hitting_recall=K)
            print(f"\n  ===== Hits@{K} (first hitting time) =====")
            for ti, t in enumerate(sorted(rpt.keys())):
                if ti < len(hits):
                    print(f"\t Dialog Length {t}: {round(hits[ti], 2)}%")

    last = max(rpt.keys())
    final = np.array(rpt[last])
    print(f"\n  --- Final turn t={last} ---")
    for k in [1, 5, 10, 50, 100]:
        print(f"    R@{k}: {(final <= k).mean() * 100:.2f}%")
    print(f"    MedianR={np.median(final):.0f}  MeanR={final.mean():.1f}  "
          f"MRR={(1.0 / final).mean():.4f}")

    return {"rank_per_turn": dict(rpt),
            "r_per_turn": dict(r_per_turn),
            "d_per_turn": dict(d_per_turn)}


# ══════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════
def main():
    p = argparse.ArgumentParser(description="v3 §2 test-time pipeline")
    p.add_argument("--mode", choices=["embed_gallery", "test", "offline", "all"],
                   default="test")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--model_ckpt", type=str, required=True,
                   help="HyperbolicV3Model checkpoint, e.g. "
                        "checkpoints/hyperbolic_v3/best.pth")
    p.add_argument("--blip_model_path", type=str,
                   default="path/to/blip-itm-large-coco")
    p.add_argument("--blip_finetuned_path", type=str, default=None)
    p.add_argument("--image_dir", type=str, required=True)
    p.add_argument("--search_space", type=str,
                   default="data/Search_Space_val_50k.json")
    p.add_argument("--test_data", type=str,
                   default="data/VisDial_v1.0_queries_val.json")
    p.add_argument("--gallery_cache", type=str,
                   default="checkpoints/test/gallery_v3.pt")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--max_rounds", type=int, default=10)
    p.add_argument("--k_candidates", type=int, default=5)
    p.add_argument("--num_samples", type=int, default=None)
    # selector knobs (v3 §2 defaults)
    p.add_argument("--k_max", type=int, default=200)
    p.add_argument("--k_min", type=int, default=5)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--d_ref", type=float, default=None,
                   help="Reference depth for Layer-3 (defaults to gallery median r(v))")
    p.add_argument("--eta", type=float, default=0.95)
    p.add_argument("--tau", type=float, default=0.5,
                   help="Softmax temperature for Layer-1 distance softmax")
    p.add_argument("--cone_min_radius", type=float, default=0.1,
                   help="K constant for half_aperture (v3 §0)")
    p.add_argument("--rho_frac", type=float, default=0.5,
                   help="ρ = rho_frac · ψ(h_t) (v3 §2.2)")
    p.add_argument("--mu0", type=float, default=1.0,
                   help="μ_0 in μ_t = μ_0 · exp(-κ t/T) (v3 §2.4)")
    p.add_argument("--kappa_decay", type=float, default=1.5,
                   help="κ in μ_t = μ_0 · exp(-κ t/T) (v3 §2.4)")
    p.add_argument("--frechet_threshold", type=int, default=50)
    # ── idea.md ablations (selector-side) ─────────────────────────────
    p.add_argument("--signal", choices=["cone", "buse", "both"], default="both",
                   help="idea.md row 1: which score(s) drive selection.")
    p.add_argument("--mu_mode", choices=["decay", "const"], default="decay",
                   help="idea.md row 2: μ_t schedule (decay vs constant).")
    p.add_argument("--rho_mode", choices=["adaptive", "fixed"], default="adaptive",
                   help="idea.md row 3: ρ adaptive (ψ/2) vs fixed.")
    p.add_argument("--rho_fixed", type=float, default=math.pi / 4,
                   help="ρ in radians when --rho_mode fixed.")
    p.add_argument("--kt_mode",
                   choices=["adaptive", "fixed", "kmeans", "uniform"],
                   default="adaptive",
                   help="Image candidate set construction: adaptive "
                        "(v3 §2.5 3-layer), fixed (top-K by Layer-1 softmax), "
                        "kmeans (cluster gallery, pick centroid-closest as "
                        "representatives), or uniform (random sample).")
    p.add_argument("--kt_fixed", type=int, default=50,
                   help="|C_t| when --kt_mode is fixed/kmeans/uniform.")
    p.add_argument("--kt_seed", type=int, default=None,
                   help="Seed for the kmeans/uniform candidate constructions "
                        "(reproducibility).")
    p.add_argument("--q_select", choices=["score", "random"], default="score",
                   help="Question selection rule: 'score' (v3 §2.4 sub-cone "
                        "+ Busemann) or 'random' (uniform sample over the k "
                        "candidates — sanity baseline).")
    p.add_argument("--q_select_seed", type=int, default=None,
                   help="Seed for the --q_select random RNG (reproducibility).")
    p.add_argument("--use_mllm_lookahead", action="store_true",
                   help="idea.md row 9: per-candidate MLLM-simulated answer "
                        "to build h_{t+1}^(i) instead of q-only. WARNING — "
                        "this calls the human-answer MLLM k_candidates × "
                        "max_rounds times per sample.")
    # LLM
    p.add_argument("--llm_api_key", type=str, default="EMPTY")
    p.add_argument("--llm_api_base", type=str,
                   default="http://localhost:8000/v1")
    p.add_argument("--llm_model", type=str, default="Qwen2-72B-Instruct")
    args = p.parse_args()

    device = torch.device(f"cuda:{args.gpu}"
                          if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    text_fn, image_fn, preprocess = build_blip_base(
        blip_model_path=args.blip_model_path,
        device=device,
        blip_finetuned_path=args.blip_finetuned_path,
    )
    model = load_hyp_model(args.model_ckpt, device)

    gallery_data = None
    if args.mode in ("embed_gallery", "all"):
        with open(args.search_space, "r") as f:
            gallery_paths = json.load(f)
        gallery_data = embed_gallery(
            image_fn, preprocess, model, gallery_paths, args.image_dir,
            device, batch_size=args.batch_size, save_path=args.gallery_cache,
        )
    if args.mode in ("test", "offline"):
        if not os.path.exists(args.gallery_cache):
            print(f"Gallery cache not found: {args.gallery_cache}. "
                  f"Run --mode embed_gallery first.")
            return
        gallery_data = load_gallery(args.gallery_cache)

    if args.mode in ("test", "offline", "all"):
        with open(args.test_data, "r", encoding="utf-8") as f:
            test_data = json.load(f)
        print(f"Test data: {len(test_data)} samples from {args.test_data}")

    selector_cfg = {
        "k_max": args.k_max, "k_min": args.k_min, "gamma": args.gamma,
        "d_ref": args.d_ref, "eta": args.eta, "tau": args.tau,
        "cone_min_radius": args.cone_min_radius, "rho_frac": args.rho_frac,
        "mu0": args.mu0, "kappa_decay": args.kappa_decay,
        "frechet_threshold": args.frechet_threshold,
        # idea.md ablation knobs
        "signal": args.signal, "mu_mode": args.mu_mode,
        "rho_mode": args.rho_mode, "rho_fixed": args.rho_fixed,
        "kt_mode": args.kt_mode, "kt_fixed": args.kt_fixed,
        "kt_seed": args.kt_seed,
        "q_select": args.q_select, "q_select_seed": args.q_select_seed,
        "use_mllm_lookahead": args.use_mllm_lookahead,
    }
    llm_cfg = {
        "api_key": args.llm_api_key, "api_base": args.llm_api_base,
        "model_name": args.llm_model,
    }

    if args.mode in ("test", "all"):
        run_interactive_test(
            model, text_fn, gallery_data, test_data, args.image_dir, device,
            max_rounds=args.max_rounds, k_candidates=args.k_candidates,
            num_samples=args.num_samples,
            selector_cfg=selector_cfg, llm_cfg=llm_cfg,
        )

    if args.mode == "offline":
        run_offline_eval(model, text_fn, gallery_data, test_data, device,
                         num_samples=args.num_samples)

    print("\nDone.")


if __name__ == "__main__":
    main()
