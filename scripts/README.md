# v3 训练 / 测试流程 (技术路线--v3.md)

1. **编码训练集**: `bash scripts/emb_train_data.sh`
   - 用 BLIP 编码 VisDial 到 `embeddings/VisDial_blip_v3/`. v3 需要
     `q_only_embeddings` 和 `a_only_embeddings` 两路特征 (W^q · f(q) + W^a · f(a)).
   - 若 cache 缺 a_only, `data/visdial_dataset.py` 自动用 `(qa - q_only)` 代理.
2. **训练 v3 模型**: `bash scripts/stage1.sh`
   - 损失: `L_align + 0.1·L_ent + 0.3·L_rad + 0.05·L_orth` (configs/hyperbolic.yaml).
   - 输出 `checkpoints/hyperbolic/{latest,best}.pth`.
3. **编码测试 gallery**: 取消 `scripts/test_stage1.sh` 里 `--mode embed_gallery` 段的注释并运行.
4. **交互式 LLM 测试**: `bash scripts/test_stage1.sh`
   - selector 实现 v3 §2 子锥切割 + Busemann 方向对齐, 评分阶段不调 MLLM.
   - 每轮只对最终选中的 q_{t+1} 调一次 MLLM 拿真实 a.

不想跑实时模拟时, 用 `bash scripts/eval.sh` (走 v3 离线 GT 对话评估).

更换基座 BLIP 模型时需要从第 1 步重新跑 (重新编码).

## 消融实验 (idea.md 9 行)

`scripts/ablations.sh` 提供完整的 ablation suite. 用法:

```bash
bash scripts/ablations.sh 1     # row 1: signal=cone/buse/both
bash scripts/ablations.sh 2     # row 2: μ_t const vs decay
bash scripts/ablations.sh 3     # row 3: ρ adaptive vs fixed
bash scripts/ablations.sh 4a    # row 4a: 移除 L_rad
bash scripts/ablations.sh 4b    # row 4b: 移除 L_ent
bash scripts/ablations.sh 4c    # row 4c: 移除 L_orth
bash scripts/ablations.sh 5     # row 5: no_increment (bag-of-rounds)
bash scripts/ablations.sh 6     # row 6: merge_qa (W^q == W^a)
bash scripts/ablations.sh 7     # row 7: geometry=euclidean
bash scripts/ablations.sh 8     # row 8: 等权 align (β=0)
bash scripts/ablations.sh 9     # row 9: MLLM lookahead vs q-only
bash scripts/ablations.sh all   # 跑全部
```

每个 ablation:
- ckpt → `checkpoints/ablations/<tag>/best.pth`
- gallery → `checkpoints/test/gallery_<tag>.pt`
- log → `logs/abl_<tag>_*.log`

Baseline (无消融) 走主表 `scripts/stage1.sh` + `scripts/test_stage1.sh`,
ckpt 在 `checkpoints/hyperbolic/best.pth`。test-only 的 row 1/2/3/9 复用
baseline ckpt; retrain 的 row 4/5/6/7/8 各自从头训练。

