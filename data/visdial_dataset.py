"""
Dataset loader for the v3 hyperbolic dialog model.

Cache schema (produced by `embed_VisDial_dataset.py`):
  - image_embedding   : (D,)
  - caption_embedding : (D,)
  - qa_embeddings     : (K, D)   "question: q? answer: a."
  - q_only_embeddings : (K, D)   "question: q?"
  - a_only_embeddings : (K, D)   "answer: a."          [optional, v3 §1.2]

v3 needs separate q and a features (W^q · f(q) + W^a · f(a)).
If `a_only_embeddings` is missing from the cache, we fall back to a feature-
space proxy `a_proxy = qa - q_only` so the rest of the v3 pipeline still
runs; re-encode the cache with the updated `embed_VisDial_dataset.py` to
get the proper a-only features.

Per-sample output (`__getitem__`):
  caption_emb : (D,)
  qa_embs     : (T, D)        kept for backward compatibility
  q_embs      : (T, D)        f_t(q)
  a_embs      : (T, D)        f_t(a)  (or qa-q proxy if absent)
  image_emb   : (D,)
  num_rounds  : int
  has_a_only  : bool          True iff cache carried a_only_embeddings
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


class PrecomputedBLIPDataset(Dataset):
    """Loads BLIP feature dataset, exposing q-only & a-only side channels."""

    def __init__(
        self,
        data_dir: str,
        max_rounds: int = 10,
    ):
        super().__init__()
        from datasets import load_from_disk
        self.dataset = load_from_disk(data_dir)
        self.max_rounds = max_rounds
        cols = set(self.dataset.column_names)
        self.has_q_only = "q_only_embeddings" in cols
        self.has_a_only = "a_only_embeddings" in cols
        if not self.has_a_only:
            print(
                f"[PrecomputedBLIPDataset] '{data_dir}' has no "
                f"'a_only_embeddings' — falling back to (qa - q_only) proxy "
                f"for v3's W^a input. Re-encode for proper a-only features."
            )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]

        image_emb = torch.tensor(np.asarray(item["image_embedding"]),
                                 dtype=torch.float32)
        caption_emb = torch.tensor(np.asarray(item["caption_embedding"]),
                                   dtype=torch.float32)
        qa_embs = torch.tensor(np.asarray(item["qa_embeddings"]),
                               dtype=torch.float32)

        T = min(qa_embs.shape[0], self.max_rounds)
        qa_embs = qa_embs[:T]
        D = qa_embs.shape[-1] if qa_embs.ndim == 2 else caption_emb.shape[-1]

        if self.has_q_only:
            q_embs = torch.tensor(np.asarray(item["q_only_embeddings"]),
                                  dtype=torch.float32)[:T]
            if q_embs.shape[0] < T:
                q_embs = torch.cat(
                    [q_embs, torch.zeros(T - q_embs.shape[0], D)], dim=0
                )
        else:
            q_embs = torch.zeros(T, D)

        if self.has_a_only:
            a_embs = torch.tensor(np.asarray(item["a_only_embeddings"]),
                                  dtype=torch.float32)[:T]
            if a_embs.shape[0] < T:
                a_embs = torch.cat(
                    [a_embs, torch.zeros(T - a_embs.shape[0], D)], dim=0
                )
        else:
            # Proxy: a ≈ qa - q (in BLIP feature space). L2-renormalize so
            # the magnitude matches the other rows. Better than nothing if
            # the cache lacks a-only.
            a_embs = qa_embs - q_embs
            a_embs = F.normalize(a_embs, dim=-1) if a_embs.numel() > 0 else a_embs

        return {
            "caption_emb": caption_emb,        # (D,)
            "qa_embs":     qa_embs,             # (T, D)  full qa template
            "q_embs":      q_embs,              # (T, D)  f_t(q)
            "a_embs":      a_embs,              # (T, D)  f_t(a) or proxy
            "image_emb":   image_emb,           # (D,)
            "num_rounds":  T,
            "has_a_only":  bool(self.has_a_only),
        }


def precomputed_collate_fn(batch):
    """Pad the per-turn streams to the batch's max T and build a bool mask."""
    max_t = max(item["num_rounds"] for item in batch)
    D = batch[0]["caption_emb"].shape[-1]

    cap_list, qa_list, q_list, a_list, img_list, rounds = [], [], [], [], [], []
    has_a_only = True
    for item in batch:
        t = item["num_rounds"]
        qa = item["qa_embs"]
        q = item["q_embs"]
        a = item["a_embs"]
        if t < max_t:
            pad = torch.zeros(max_t - t, D)
            qa = torch.cat([qa, pad], dim=0)
            q = torch.cat([q, pad], dim=0)
            a = torch.cat([a, pad], dim=0)
        qa_list.append(qa)
        q_list.append(q)
        a_list.append(a)
        cap_list.append(item["caption_emb"])
        img_list.append(item["image_emb"])
        rounds.append(t)
        has_a_only &= bool(item.get("has_a_only", False))

    qa_mask = torch.zeros(len(batch), max_t, dtype=torch.bool)
    for i, t in enumerate(rounds):
        qa_mask[i, :t] = True

    return {
        "caption_embs": torch.stack(cap_list),
        "qa_embs":      torch.stack(qa_list),
        "q_embs":       torch.stack(q_list),
        "a_embs":       torch.stack(a_list),
        "image_embs":   torch.stack(img_list),
        "num_rounds":   torch.tensor(rounds, dtype=torch.long),
        "qa_mask":      qa_mask,
        "has_a_only":   has_a_only,
    }


def build_precomputed_dataloader(
    data_dir: str,
    batch_size: int = 512,
    num_workers: int = 4,
    max_rounds: int = 10,
    shuffle: bool = True,
):
    dataset = PrecomputedBLIPDataset(data_dir=data_dir, max_rounds=max_rounds)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=precomputed_collate_fn,
        pin_memory=True,
        drop_last=shuffle,
    )


# ──────────────────────────────────────────────
#  Image gallery loader (unchanged; used by eval scripts)
# ──────────────────────────────────────────────
class ImageGalleryDataset(Dataset):
    def __init__(self, gallery_path: str):
        data = torch.load(gallery_path, map_location="cpu")
        self.embeddings = data["embeddings"].float()
        self.filenames = data.get("filenames", [])
        self.dim = data.get("dim", self.embeddings.shape[-1])

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return {
            "embedding": self.embeddings[idx],
            "filename": self.filenames[idx] if idx < len(self.filenames) else "",
        }
