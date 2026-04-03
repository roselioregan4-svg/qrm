#!/bin/bash
# 改进的训练脚本 - 更好的超参数配置

python /root/PlantVillage_full/qwen25vl_cls_project/train_qwen25vl_classifier.py \
  --model_name /root/autodl-tmp/Qwen2.5-VL-3B-Instruct \
  --train_dir /root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/train \
  --val_dir /root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/val \
  --label_map /root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/label2id.json \
  --display_label_map /root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/display_labels.json \
  --output_dir /root/PlantVillage_full/qwen25vl_cls_project/outputs/lora_potato_improved \
  --epochs 3 \
  --batch_size 2 \
  --grad_accum 8 \
  --lr 2e-4 \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --logging_steps 10 \
  --save_steps 50 \
  --eval_steps 50 \
  --use_weighted_sampler \
  --warmup_ratio 0.1

# 关键改进：
# 1. epochs: 1 -> 3 (训练更充分)
# 2. batch_size: 1 -> 2 (加快训练)
# 3. grad_accum: 16 -> 8 (有效 batch_size 仍为 16)
# 4. lr: 1e-5 -> 2e-4 (学习率提高 20 倍)
# 5. lora_r: 8 -> 16 (增加模型容量)
# 6. lora_alpha: 16 -> 32 (匹配 lora_r)
# 7. warmup_ratio: 0.03 -> 0.1 (更平滑的学习率预热)
