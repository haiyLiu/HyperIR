"""
Raw VisDial dataset for Phase 1B end-to-end training.

Phase 1B 需要梯度流过 BLIP encoder + LoRA，因此不能使用预计算嵌入，
必须加载原始对话文本 + 图像，在训练时 on-the-fly 编码。

VisDial JSON 格式:
{
    "dialogs": [
        {
            "image_id": 378466,            ← int, 文件名: 000000378466.jpg (12位补零)
            "dialog": [
                {"question": 347572, "answer": 52236},   ← 索引到全局 questions/answers 列表
                ...
            ],
            "caption": "a cat sitting on a table"
        },
        ...
    ],
    "questions": ["is it a cat?", "what color is it?", ...],
    "answers": ["yes", "black and white", ...]
}

每个样本返回:
    - dialog_input_ids:     (T, seq_len) tokenized dialogue prefixes
    - dialog_attention_mask: (T, seq_len) attention masks
    - image_pixel:          (3, H, W)    preprocessed image tensor
    - num_rounds:           int
"""
from __future__ import annotations

import json
import os
from typing import Optional, List

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode


# ──────────────────────────────────────────────
#  VisDial format helpers
# ──────────────────────────────────────────────

def image_id_to_filename(image_id: int | str, ext: str = ".jpg") -> str:
    """
    将 VisDial image_id 转换为本地文件名。
    378466 → "000000378466.jpg" (12位补零)
    """
    return str(image_id).zfill(12) + ext


def build_visdial_prefixes(
    dialog_rounds: list[dict],
    caption: str,
    questions_pool: list[str],
    answers_pool: list[str],
    sep_token: str = " ",
) -> list[str]:
    """
    从 VisDial 格式构建累积对话前缀序列。

    对话结构:
        caption → Q1? A1. → Q1? A1. Q2? A2. → ...

    每个前缀 = caption + 前 i 轮的 Q?A. 拼接

    Args:
        dialog_rounds: [{"question": q_idx, "answer": a_idx}, ...]
        caption: 图像描述文本
        questions_pool: 全局问题列表
        answers_pool: 全局回答列表
        sep_token: 轮次间分隔符

    Returns:
        [prefix_1, prefix_2, ..., prefix_T]
        prefix_1 = "caption Q1?"
        prefix_2 = "caption Q1? A1. Q2?"
        ...
    """
    # 构建每一轮的文本: "Qk? Ak."
    turn_texts = []
    for rnd in dialog_rounds:
        q_idx = rnd["question"]
        a_idx = rnd["answer"]

        q_text = questions_pool[q_idx] if q_idx < len(questions_pool) else ""
        a_text = answers_pool[a_idx] if a_idx < len(answers_pool) else ""

        # 确保 question 以 ? 结尾
        if q_text and not q_text.endswith("?"):
            q_text = q_text + "?"
        # 确保 answer 以 . 结尾
        if a_text and not a_text.endswith("."):
            a_text = a_text + "."

        turn_texts.append(f"{q_text} {a_text}".strip())

    # 构建累积前缀: caption + 前 i 轮
    prefixes = []
    for i in range(len(turn_texts)):
        parts = [caption] + turn_texts[: i + 1]
        prefix = sep_token.join(parts)
        prefixes.append(prefix)

    return prefixes


# ──────────────────────────────────────────────
#  Dataset
# ──────────────────────────────────────────────

class RawVisDialDataset(Dataset):
    """
    Raw VisDial dataset: 加载标准 VisDial JSON + 图像文件。

    JSON 格式:
    {
        "dialogs": [{image_id, dialog: [{question, answer}], caption}, ...],
        "questions": [...],
        "answers": [...]
    }

    每个样本返回 tokenized 对话前缀 + image tensor。
    Tokenizer 由外部传入（来自 BLIP model.tokenizer）。
    """

    def __init__(
        self,
        data_path: str,
        image_dir: str,
        tokenizer,
        max_rounds: int = 10,
        max_text_len: int = 200,
        image_size: int = 224,
        sep_token: str = " ",
    ):
        super().__init__()
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.max_rounds = max_rounds
        self.max_text_len = max_text_len
        self.sep_token = sep_token
        self.image_size = image_size

        # Load VisDial JSON
        with open(data_path, "r", encoding="utf-8") as f:
            raw = json.load(f)["data"]

        self.dialogs = raw["dialogs"]
        self.questions_pool = raw["questions"]
        self.answers_pool = raw["answers"]

        print(f"Loaded VisDial: {len(self.dialogs)} dialogs, "
              f"{len(self.questions_pool)} questions, "
              f"{len(self.answers_pool)} answers")

        # Image transform (same as BLIP / embed_retrieval_dataset.py)
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size),
                             interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ])

    def __len__(self):
        return len(self.dialogs)

    def __getitem__(self, idx):
        item = self.dialogs[idx]

        # ── Parse dialog ──
        dialog_rounds = item["dialog"]
        caption = item.get("caption", "")

        # Build cumulative dialogue prefixes
        prefixes = build_visdial_prefixes(
            dialog_rounds=dialog_rounds,
            caption=caption,
            questions_pool=self.questions_pool,
            answers_pool=self.answers_pool,
            sep_token=self.sep_token,
        )

        # Truncate to max_rounds
        num_rounds = min(len(prefixes), self.max_rounds)
        prefixes = prefixes[:num_rounds]

        # Handle edge case: no dialog rounds
        if num_rounds == 0:
            prefixes = [caption if caption else ""]
            num_rounds = 1

        # Tokenize all prefixes
        tokenized = self.tokenizer(
            prefixes, padding='max_length', truncation=True,
            max_length=self.max_text_len, return_tensors="pt",
        )

        # ── Load image ──
        image_id = item["image_id"]
        img_filename = image_id_to_filename(image_id)
        img_path = os.path.join(self.image_dir, img_filename)

        try:
            image = Image.open(img_path).convert("RGB")
            image_pixel = self.transform(image)
        except Exception as e:
            # Fallback: try common extensions
            loaded = False
            for ext in [".jpg", ".png", ".jpeg"]:
                alt_path = os.path.join(self.image_dir, image_id_to_filename(image_id, ext))
                if os.path.exists(alt_path):
                    try:
                        image = Image.open(alt_path).convert("RGB")
                        image_pixel = self.transform(image)
                        loaded = True
                        break
                    except Exception:
                        continue
            if not loaded:
                image_pixel = torch.zeros(3, self.image_size, self.image_size)

        return {
            "dialog_input_ids": tokenized.input_ids,           # (T, seq_len)
            "dialog_attention_mask": tokenized.attention_mask,  # (T, seq_len)
            "image_pixel": image_pixel,                         # (3, H, W)
            "num_rounds": num_rounds,
        }


# ──────────────────────────────────────────────
#  Collate
# ──────────────────────────────────────────────

def raw_collate_fn(batch):
    """
    Collate for RawVisDialDataset.
    Pads to max turns in the batch.
    """
    max_t = max(item["num_rounds"] for item in batch)
    seq_len = batch[0]["dialog_input_ids"].shape[-1]

    all_ids = []
    all_amask = []
    all_images = []
    all_rounds = []

    for item in batch:
        t = item["num_rounds"]
        ids = item["dialog_input_ids"]      # (t, seq_len)
        amask = item["dialog_attention_mask"]

        # Pad turns
        if t < max_t:
            pad_ids = torch.zeros(max_t - t, seq_len, dtype=ids.dtype)
            pad_amask = torch.zeros(max_t - t, seq_len, dtype=amask.dtype)
            ids = torch.cat([ids, pad_ids], dim=0)
            amask = torch.cat([amask, pad_amask], dim=0)

        all_ids.append(ids)
        all_amask.append(amask)
        all_images.append(item["image_pixel"])
        all_rounds.append(t)

    dialog_input_ids = torch.stack(all_ids)         # (B, T, seq_len)
    dialog_attention_mask = torch.stack(all_amask)   # (B, T, seq_len)
    image_pixels = torch.stack(all_images)            # (B, 3, H, W)
    num_turns = torch.tensor(all_rounds, dtype=torch.long)

    # Build turn-level mask
    B = len(batch)
    mask = torch.zeros(B, max_t, dtype=torch.bool)
    for i, t in enumerate(all_rounds):
        mask[i, :t] = True

    return {
        "dialog_input_ids": dialog_input_ids,
        "dialog_attention_mask": dialog_attention_mask,
        "image_pixels": image_pixels,
        "num_turns": num_turns,
        "mask": mask,
    }


# ──────────────────────────────────────────────
#  Dataloader builder
# ──────────────────────────────────────────────

def build_raw_dataloader(
    data_path: str,
    image_dir: str,
    tokenizer,
    batch_size: int = 16,
    num_workers: int = 4,
    max_rounds: int = 10,
    max_text_len: int = 200,
    image_size: int = 224,
    shuffle: bool = True,
):
    dataset = RawVisDialDataset(
        data_path=data_path,
        image_dir=image_dir,
        tokenizer=tokenizer,
        max_rounds=max_rounds,
        max_text_len=max_text_len,
        image_size=image_size,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=raw_collate_fn,
        pin_memory=True,
        drop_last=shuffle,
    )
