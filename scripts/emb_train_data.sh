# Encode the VisDial training set into BLIP features (v3 needs both
# q_only and a_only side channels for ΔU_t = W^q·f(q) + W^a·f(a)).
# 编码 VisDial 训练集到 BLIP 特征 (v3 需要 q_only + a_only 两路).
#
# If the cache lacks `a_only_embeddings`, data/visdial_dataset.py will
# fall back to a (qa - q_only) proxy with reduced precision.
nohup python data/embed_VisDial_dataset.py \
      --dialog_path           path/to/VisDial/VisDial_v1.0_train.parquet \
      --image_dir             path/to/VisDial/images \
      --blip_model_path       path/to/blip-itm-large-coco \
      --out_dir               embeddings/VisDial_blip_v3 \
      --gpus                  0,1 \
    > logs/emb_train_data_v3.log 2>&1 &

# --blip_finetuned_path   path/to/chatir_finetune.ckpt   # optional
