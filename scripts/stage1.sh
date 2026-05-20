# cd chatir
# v3 训练 (技术路线--v3.md §1):
#   L = L_align + 0.1·L_ent + 0.3·L_rad + 0.05·L_orth
# checkpoint 输出到 configs/hyperbolic.yaml :: train.output_dir
# (默认 checkpoints/hyperbolic/{latest,best}.pth)
nohup python train_hyperbolic.py \
    --config configs/hyperbolic.yaml \
    --gpu 0 \
    > logs/train_hyperbolic.log 2>&1 &

# 续训 (从 best.pth 继续):
# nohup python train_hyperbolic.py \
#     --config configs/hyperbolic.yaml \
#     --resume checkpoints/hyperbolic/best.pth \
#     --gpu 0 \
#     > logs/train_hyperbolic_resume.log 2>&1 &
