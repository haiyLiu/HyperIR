<div align="center">

# HyperIR

**Hyperbolic Interactive Image Retrieval via Dialog**

*Lorentz-space dialog modeling with sub-cone + Busemann question selection.*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style](https://img.shields.io/badge/style-PEP8-ff69b4.svg)]()

[English](#-english) · [中文](#-中文)

</div>

---

<a id="-english"></a>

## ✨ English

### Overview

**HyperIR** is a research codebase for **multi-round dialog-based image retrieval** that models the
dialog state in **hyperbolic (Lorentz) space**. Each turn moves the latent state outward along a
tangent-space increment, and the agent picks the next question using a geometry-aware
**sub-cone cut + Busemann direction** scoring rule — *without* invoking an MLLM for every
candidate.

```
u_0   = W^c · f_t(caption)                       ∈ T_o
Δu_t  = W^q · f_t(q_t) + W^a · f_t(a_t)          ∈ T_o
α_t   = σ(MLP([u_{t-1}; Δu_t]))                  scalar gate
u_t   = u_{t-1} + α_t · Δu_t
h_t   = exp_o^c(u_t)                             ∈ L^n_c
v     = exp_o^c(W^v · f_v(image))
```

### Key ideas

| Component                | What it does                                                                                |
|--------------------------|---------------------------------------------------------------------------------------------|
| **Tangent accumulation** | Adds each `Δu_t` in the tangent space at the origin, then exponentiates once back to `L^n`. |
| **Angular alignment**    | InfoNCE on the `Ξ(h_t, v)` Lorentz angle with a curriculum `w_t = 1 + β(T−t)/T`.            |
| **Entailment cone**      | Chain-extended entailment loss enforcing the *part-of-trajectory* ordering up to `v`.       |
| **Radial monotonicity**  | Hinge + cap on `r(h_t)` so the trajectory drifts outward but never past `r(v)`.             |
| **QA decorrelation**     | Per-turn cosine penalty on `W^q f(q)` vs `W^a f(a)`.                                        |
| **Sub-cone selector**    | Test-time question scoring via half-aperture sub-cones + Busemann depth (no MLLM per cand). |

### Repository layout

```
HyperIR/
├── configs/
│   └── hyperbolic.yaml          # main v3 training config (+ ablation switches)
├── data/
│   ├── visdial_dataset.py       # precomputed-BLIP dataloader for training
│   ├── visdial_raw_dataset.py   # raw image+dialog loader (end-to-end variant)
│   └── __init__.py
├── hyperbolic/
│   ├── model_v3.py              # HyperbolicV3Model (W^c/W^q/W^a/W^v + gated)
│   ├── lorentz_v3.py            # exp/log, parallel transport, Busemann
│   ├── losses_v3.py             # angular / entailment / radial / orth losses
│   ├── geometry.py              # geometry dispatcher (Hyperbolic vs Euclidean)
│   ├── projector.py · gru_projector.py · losses.py · ...  (legacy v2 stack)
│   └── __init__.py
├── scripts/
│   ├── emb_train_data.sh        # precompute BLIP features on VisDial
│   ├── stage1.sh                # train the v3 model
│   ├── test_stage1.sh           # interactive LLM retrieval test
│   ├── ablations.sh             # full ablation suite (9 rows)
│   └── README.md
├── train_hyperbolic.py          # training entry point
├── test_stage1.py               # test-time pipeline (gallery embed + retrieval)
├── LICENSE
└── README.md
```

### Setup

```bash
# 1. Clone
git clone https://github.com/<your-org>/HyperIR.git
cd HyperIR

# 2. Create env (Python 3.10+)
python -m venv .venv && source .venv/bin/activate     # (Linux/Mac)
# .venv\Scripts\Activate.ps1                          # (Windows PowerShell)

# 3. Install deps
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets pyyaml tqdm pillow numpy scikit-learn
```

Recommended hardware: a single 24 GB GPU is enough for `batch_size=512` at `feature_dim=256`.

### Data preparation

This project trains on [VisDial v1.0](https://visualdialog.org/data) over COCO 2017 images.
Expected directory layout (paths are configurable via the YAML / CLI):

```
path/to/coco/2017/                    ← COCO val2017 / train2017 images
path/to/VisDial/VisDial_v1.0_train.parquet
data/VisDial/VisDial_v1.0_queries_val.json
data/Search_Space_val_50k.json        ← 50k retrieval gallery
```

BLIP weights:

```
path/to/blip-itm-large-coco/          ← HuggingFace BLIP-ITM-Large checkpoint
```

Edit `configs/hyperbolic.yaml` and the shell scripts so the placeholder paths
(`path/to/...`) point at your filesystem.

### Quick start

```bash
# 1. Pre-compute BLIP embeddings for VisDial
bash scripts/emb_train_data.sh

# 2. Train the v3 hyperbolic model
bash scripts/stage1.sh
#  → checkpoints/hyperbolic/{latest,best}.pth

# 3. Encode the retrieval gallery
#    (uncomment the `--mode embed_gallery` block in scripts/test_stage1.sh)
bash scripts/test_stage1.sh

# 4. Interactive multi-round retrieval test
bash scripts/test_stage1.sh
```

For an **LLM-free** sanity check, run the offline GT-dialog evaluation:

```bash
python test_stage1.py --mode offline \
  --model_ckpt checkpoints/hyperbolic/best.pth \
  --gallery_cache checkpoints/test/gallery_v3.pt \
  --test_data data/VisDial/VisDial_v1.0_queries_val.json \
  --max_rounds 10 --gpu 0
```

### Loss

```
L  =  L_align  +  λ_ent · L_ent  +  λ_rad · L_rad  +  λ_orth · L_orth
                (defaults: 0.1,           0.3,             0.05)
```

* **`L_align`** — angular InfoNCE on `Ξ(h_t, v)` with curriculum weighting.
* **`L_ent`**   — chain-extended entailment cone (h_0 ≼ h_1 ≼ … ≼ h_T ≼ v).
* **`L_rad`**   — radial monotonicity hinge + cap (`h_T` must not overshoot `v`).
* **`L_orth`**  — per-turn `|cos(W^q f(q), W^a f(a))|` decorrelation.

### Configuration

All hyperparameters live in `configs/hyperbolic.yaml`. The block worth knowing first:

```yaml
feature_dim: 256          # BLIP text_proj / vision_proj output dim
tangent_dim: 256          # W^q / W^a / W^c / W^v output dim
curvature_init: 1.0       # c, softplus(log_c) + floor
learn_curvature: true     # ablation: false to disable

loss:
  lambda_align:    1.0
  lambda_ent:      0.1
  lambda_rad:      0.3
  lambda_orth:     0.05
  beta_curriculum: 0.5    # 0 → equal weighting per turn
```

### License

Released under the [MIT License](LICENSE).

---

<a id="-中文"></a>

## ✨ 中文

### 简介

**HyperIR** 是一个**多轮对话图像检索**的研究代码库，将对话状态建模在**双曲（Lorentz）空间**中。
每一轮对话沿切空间增量将隐状态向外推移，下一个问题由**几何感知的子锥切割 + Busemann
方向**评分规则选出 —— **不需要**对每个候选问题都调用一次 MLLM。

```
u_0   = W^c · f_t(caption)                       ∈ T_o
Δu_t  = W^q · f_t(q_t) + W^a · f_t(a_t)          ∈ T_o
α_t   = σ(MLP([u_{t-1}; Δu_t]))                  标量门控
u_t   = u_{t-1} + α_t · Δu_t
h_t   = exp_o^c(u_t)                             ∈ L^n_c
v     = exp_o^c(W^v · f_v(image))
```

### 核心设计

| 模块             | 作用                                                                       |
|------------------|----------------------------------------------------------------------------|
| **切空间累加**   | 在原点切空间累加每轮 `Δu_t`，最后一次性 exp 映回流形 `L^n`。               |
| **角度对齐损失** | 基于 Lorentz 角 `Ξ(h_t, v)` 的 InfoNCE + 课程权重 `w_t = 1 + β(T−t)/T`。  |
| **链式 cone**    | 强制 `h_0 ≼ h_1 ≼ ... ≼ h_T ≼ v` 的 entailment 顺序。                    |
| **径向单调**     | hinge + cap：轨迹应单调向外，但不应超过 `r(v)`。                          |
| **QA 解耦**      | 每轮 `W^q f(q)` 与 `W^a f(a)` 的余弦正交正则化。                          |
| **子锥选择器**   | 测试阶段用半孔径子锥 + Busemann 深度评分，无需逐候选调用 MLLM。           |

### 仓库结构

```
HyperIR/
├── configs/
│   └── hyperbolic.yaml          # v3 主训练配置 (含消融开关)
├── data/
│   ├── visdial_dataset.py       # 预计算 BLIP 特征加载器
│   ├── visdial_raw_dataset.py   # 原始图像+对话加载器
│   └── __init__.py
├── hyperbolic/
│   ├── model_v3.py              # HyperbolicV3Model 主体
│   ├── lorentz_v3.py            # exp / log / 平行传输 / Busemann
│   ├── losses_v3.py             # 四个损失
│   ├── geometry.py              # 双曲/欧氏几何分发器
│   └── __init__.py
├── scripts/
│   ├── emb_train_data.sh        # 预计算 VisDial 的 BLIP 特征
│   ├── stage1.sh                # 训练 v3 模型
│   ├── test_stage1.sh           # 交互式 LLM 检索测试
│   ├── ablations.sh             # 消融实验脚本
│   └── README.md
├── train_hyperbolic.py          # 训练入口
├── test_stage1.py               # 测试入口
├── LICENSE
└── README.md
```

### 环境安装

```bash
# 1. 克隆
git clone https://github.com/<your-org>/HyperIR.git
cd HyperIR

# 2. 创建虚拟环境 (Python 3.10+)
python -m venv .venv && source .venv/bin/activate     # Linux / Mac
# .venv\Scripts\Activate.ps1                          # Windows PowerShell

# 3. 安装依赖
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets pyyaml tqdm pillow numpy scikit-learn
```

推荐硬件：单卡 24GB 显存即可支持 `feature_dim=256, batch_size=512`。

### 数据准备

本项目在 [VisDial v1.0](https://visualdialog.org/data) + COCO 2017 上训练。建议目录结构如下
（具体路径可通过 YAML / 命令行参数自由配置）：

```
path/to/coco/2017/                    ← COCO val2017 / train2017 图像
path/to/VisDial/VisDial_v1.0_train.parquet
data/VisDial/VisDial_v1.0_queries_val.json
data/Search_Space_val_50k.json        ← 50k 检索库
```

BLIP 模型权重：

```
path/to/blip-itm-large-coco/          ← HuggingFace BLIP-ITM-Large 检查点
```

请编辑 `configs/hyperbolic.yaml` 和 `scripts/` 中的 shell 脚本，把占位路径
`path/to/...` 替换成你自己的路径。

### 快速开始

```bash
# 1. 预计算 VisDial 的 BLIP 特征
bash scripts/emb_train_data.sh

# 2. 训练 v3 双曲模型
bash scripts/stage1.sh
#  → 输出 checkpoints/hyperbolic/{latest,best}.pth

# 3. 编码检索库 (gallery)
#    (取消 scripts/test_stage1.sh 中 `--mode embed_gallery` 段的注释后运行)
bash scripts/test_stage1.sh

# 4. 交互式多轮检索测试
bash scripts/test_stage1.sh
```

如果想跳过 LLM 直接在 GT 对话上评估，可使用离线模式：

```bash
python test_stage1.py --mode offline \
  --model_ckpt checkpoints/hyperbolic/best.pth \
  --gallery_cache checkpoints/test/gallery_v3.pt \
  --test_data data/VisDial/VisDial_v1.0_queries_val.json \
  --max_rounds 10 --gpu 0
```

### 损失函数

```
L  =  L_align  +  λ_ent · L_ent  +  λ_rad · L_rad  +  λ_orth · L_orth
                (默认值: 0.1,            0.3,             0.05)
```

* **`L_align`** — 基于 `Ξ(h_t, v)` 的角度 InfoNCE + 课程权重。
* **`L_ent`**   — 链式 entailment cone，覆盖 h_0 ≼ ... ≼ h_T ≼ v。
* **`L_rad`**   — 径向 hinge + cap (`h_T` 不能超过 `r(v)`)。
* **`L_orth`**  — 逐轮 `|cos(W^q f(q), W^a f(a))|` 解耦正则。

### 配置

所有超参数集中在 `configs/hyperbolic.yaml`，最值得先了解的段落：

```yaml
feature_dim: 256          # BLIP text_proj / vision_proj 输出维度
tangent_dim: 256          # W^q / W^a / W^c / W^v 输出维度
curvature_init: 1.0       # 曲率 c，softplus(log_c) + floor
learn_curvature: true     # 消融: false 则曲率固定

loss:
  lambda_align:    1.0
  lambda_ent:      0.1
  lambda_rad:      0.3
  lambda_orth:     0.05
  beta_curriculum: 0.5    # 0 → 各轮等权
```

### 许可证

本项目采用 [MIT License](LICENSE) 开源。
