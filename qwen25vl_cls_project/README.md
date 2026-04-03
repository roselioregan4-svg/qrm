# PlantVillage Qwen2.5-VL Normal Classification Project

This project is created inside:

`D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project`

Goal: standard multiclass classification (not discriminator).

## Files

- `analyze_dataset.py`: dataset inspection + class recommendation
- `prepare_data.py`: build train/val/test folders + label map
- `download_model.py`: download Qwen2.5-VL from Hugging Face
- `train_qwen25vl_classifier.py`: LoRA finetune for multiclass generation
- `infer_qwen25vl_classifier.py`: prediction with top-k
- `eval_classifier.py`: accuracy, per-class accuracy, confusion matrix

## 1) Analyze dataset

```bash
python analyze_dataset.py \
  --dataset_root "D:\新建文件夹 (4)\PlantVillage_full" \
  --raw_type color \
  --output_dir "D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project\outputs\analysis"
```

## 2) Prepare data (recommended overlap classes)

```bash
python prepare_data.py \
  --dataset_root "D:\新建文件夹 (4)\PlantVillage_full" \
  --raw_type color \
  --class_mode recommended_full \
  --output_dir "D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project\data\pv_cls" \
  --val_ratio 0.1 \
  --seed 42
```

## 3) Download model

```bash
python download_model.py \
  --model_id Qwen/Qwen2.5-VL-3B-Instruct \
  --cache_dir "D:\models"
```

## 4) Train

```bash
python train_qwen25vl_classifier.py \
  --model_name Qwen/Qwen2.5-VL-3B-Instruct \
  --train_dir "D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project\data\pv_cls\train" \
  --val_dir "D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project\data\pv_cls\val" \
  --label_map "D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project\data\pv_cls\label2id.json" \
  --output_dir "D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project\outputs\lora" \
  --max_steps 5
```

## 5) Inference

```bash
python infer_qwen25vl_classifier.py \
  --model_name Qwen/Qwen2.5-VL-3B-Instruct \
  --lora_path "D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project\outputs\lora\checkpoint-final" \
  --image_or_dir "D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project\data\pv_cls\test" \
  --label_map "D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project\data\pv_cls\label2id.json" \
  --topk 3 \
  --output "D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project\outputs\pred_test.jsonl"
```

## 6) Evaluate

```bash
python eval_classifier.py \
  --test_dir "D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project\data\pv_cls\test" \
  --pred_file "D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project\outputs\pred_test.jsonl" \
  --output_dir "D:\新建文件夹 (4)\PlantVillage_full\qwen25vl_cls_project\outputs\eval"
```

## Notes

- Training/inference code uses Qwen2.5-VL + LoRA, same technical route as your `Ped_VLM.-main/train_intent_lora.py`.
- This is a direct multiclass label prediction pipeline, not Yes/No discrimination.
- The log-likelihood scoring approach averages per-token log-prob, which naturally handles different label lengths.
