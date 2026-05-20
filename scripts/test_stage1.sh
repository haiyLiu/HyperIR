# v3 test pipeline (technical-route §2): sub-cone + Busemann direction alignment.
# v3 测试管道 (技术路线 §2): 子锥切割 + Busemann 方向对齐.
#
# Design: scoring stage does NOT call the MLLM; per round only the chosen
# q_{t+1} triggers one MLLM call to obtain the real answer a.
# 设计: 评分阶段不调 MLLM, 每轮只对最终选中的 q_{t+1} 调一次 MLLM 拿 a.

# ── Step 1: encode the gallery with the v3 model → checkpoints/test/gallery_v3.pt ──
# nohup python test_stage1.py --mode embed_gallery \
#     --model_ckpt checkpoints/hyperbolic/best.pth \
#     --image_dir  path/to/coco/2017 \
#     --search_space data/Search_Space_val_50k.json \
#     --gallery_cache checkpoints/test/gallery_v3.pt \
#     --batch_size 1024 \
#     --gpu 0 \
#     > logs/test_stage1_embed_gallery_v3.log 2>&1 &

# ── Step 2: interactive LLM test ──
# Selector defaults (v3 §2):
#   C_t 3-layer: --k_max 200 --k_min 5 --gamma 1.0 --eta 0.95 --tau 0.5
#                --d_ref null (auto = median r(v) over gallery)
#   Sub-cone:    --cone_min_radius 0.1 --rho_frac 0.5
#   μ_t:         --mu0 1.0 --kappa_decay 1.5
#   ξ_t early/late: --frechet_threshold 50
nohup python test_stage1.py --mode test \
  --model_ckpt checkpoints/hyperbolic/best.pth \
  --image_dir path/to/coco/2017 \
  --gallery_cache checkpoints/test/gallery_v3.pt \
  --test_data data/VisDial/VisDial_v1.0_queries_val.json \
  --max_rounds 10 --k_candidates 5 \
  --k_max 200 --k_min 5 --gamma 1.0 --eta 0.95 --tau 0.5 \
  --cone_min_radius 0.1 --rho_frac 0.5 \
  --mu0 1.0 --kappa_decay 1.5 \
  --frechet_threshold 50 \
  --llm_api_base http://localhost:8000/v1 \
  --llm_model Qwen2-72B-Instruct \
  --gpu 0 \
  > logs/test_stage1_test_VisDial_v3.log 2>&1 &

# ── Step 3 (optional): offline GT-dialog evaluation (no LLM) ──
# nohup python test_stage1.py --mode offline \
#     --model_ckpt checkpoints/hyperbolic/best.pth \
#     --image_dir path/to/coco/2017 \
#     --gallery_cache checkpoints/test/gallery_v3.pt \
#     --test_data data/VisDial/VisDial_v1.0_queries_val.json \
#     --max_rounds 10 \
#     --gpu 0 \
#     > logs/test_stage1_offline_v3.log 2>&1 &
