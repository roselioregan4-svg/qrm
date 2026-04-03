# 🌱 PlantVillage 训练流程详解

## 📋 目录
1. [训练流程概述](#训练流程概述)
2. [数据准备详解](#数据准备详解)
3. [训练机制详解](#训练机制详解)
4. [推理机制详解](#推理机制详解)
5. [问题诊断](#问题诊断)
6. [改进建议](#改进建议)

---

## 训练流程概述

### 完整流程图
```
原始数据 (raw/color/)
    ↓
[1] prepare_data.py → 划分 train/val/test + 生成 label2id.json
    ↓
[2] train_qwen25vl_classifier.py → LoRA 微调 Qwen2.5-VL
    ↓
[3] infer_qwen25vl_classifier.py → 对测试集推理
    ↓
[4] eval_classifier.py → 计算准确率和混淆矩阵
```

---

## 数据准备详解

### prepare_data.py 做了什么？

```python
# 1. 读取原始数据
raw/color/
├── Potato___Early_blight/  (1000 张图片)
├── Potato___Late_blight/   (1000 张图片)
└── Potato___healthy/       (152 张图片)

# 2. 按照 leaf_id 分组（防止数据泄露）
# 同一片叶子的多张照片必须在同一个集合中

# 3. 划分数据集
train/ (70%)  → 1483 张
val/   (10%)  → 261 张
test/  (20%)  → 408 张

# 4. 生成标签映射
label2id.json:
{
  "Potato___Early_blight": 0,
  "Potato___Late_blight": 1,
  "Potato___healthy": 2
}

# 5. 可选：生成显示标签
display_labels.json:
{
  "Potato___Early_blight": "Early blight",
  "Potato___Late_blight": "Late blight",
  "Potato___healthy": "Healthy"
}
```

### 关键参数
- `--val_ratio 0.1`: 从训练集中分出 10% 作为验证集
- `--test_ratio 0.2`: 20% 数据作为测试集
- `--use_weighted_sampler`: 训练时平衡类别（重要！）

---

## 训练机制详解

### train_qwen25vl_classifier.py 的核心逻辑

#### 1️⃣ **Prompt 构建**
```python
# System Prompt
"You are a plant disease classification assistant. 
Given one leaf image, choose exactly one label from candidates."

# User Prompt (包含图片)
"Classify this leaf image.
Choose exactly one label from the candidate list below.
Return only the exact label text, no extra words.

Candidate labels:
- Early blight
- Late blight
- Healthy"

# Assistant Response (训练目标)
"Early blight"  # 只有这部分计算 loss
```

#### 2️⃣ **Label Masking 机制**
```python
# 完整输入序列
[system_tokens] [user_tokens] [image_tokens] [assistant_tokens]
     ↓               ↓             ↓                ↓
   -100           -100          -100          [真实标签ID]

# 只有 assistant 部分的 tokens 参与 loss 计算
# 其他部分被 mask 为 -100（忽略）
```

#### 3️⃣ **LoRA 微调**
```python
# 只训练 LoRA 参数（0.49% 的参数量）
trainable params: 18,576,384
all params:       3,773,199,360
trainable%:       0.4923

# LoRA 作用于这些模块：
- q_proj, k_proj, v_proj, o_proj  # Attention
- gate_proj, up_proj, down_proj   # FFN
```

#### 4️⃣ **训练超参数**
```python
--epochs 1              # ❌ 太少！建议 3-5
--batch_size 1          # 单卡可以设为 2-4
--grad_accum 16         # 有效 batch_size = 1 * 16 = 16
--lr 1e-5               # ❌ 太小！建议 2e-4
--lora_r 8              # ❌ 太小！建议 16-32
--lora_alpha 16         # 通常设为 lora_r * 2
```

---

## 推理机制详解

### infer_qwen25vl_classifier.py 的评分方法

#### Log-Likelihood Scoring
```python
# 对每个候选标签计算得分
for label in ["Early blight", "Late blight", "Healthy"]:
    # 1. 构建完整对话
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [image, text]},
        {"role": "assistant", "content": label}  # 候选标签
    ]
    
    # 2. 计算模型生成该标签的对数概率
    logits = model(messages)
    log_probs = log_softmax(logits)
    
    # 3. 只计算标签部分的 token log-prob
    label_tokens = tokenize(label)  # 例如: ["Early", " blight"]
    score = mean([log_probs[t] for t in label_tokens])
    
    # 4. 存储得分
    scores[label] = score

# 5. Softmax 归一化
probs = softmax(scores)  # 转换为概率分布

# 6. 选择最高概率的标签
pred = argmax(probs)
```

#### 为什么用 Log-Likelihood 而不是生成？
- ✅ **稳定**：不依赖生成的随机性
- ✅ **准确**：直接比较每个标签的概率
- ✅ **可控**：候选标签是固定的
- ❌ 生成方法可能产生不在候选列表中的文本

---

## 问题诊断

### 你的训练结果分析

| 指标 | Zero-shot | Fine-tuned | 提升 |
|------|-----------|------------|------|
| 准确率 | 50.49% | 53.68% | +3.19% ❌ |
| 正确数 | 206/408 | 219/408 | +13 |

### 🔍 可能的原因

#### 1. **训练不充分**
```python
--epochs 1              # 只训练 1 轮
--max_steps -1          # 实际只训练了 93 步
--lr 1e-5               # 学习率太小，参数更新幅度小
```

**证据：**
- Loss 从 0.1247 降到 0.0775（下降很快）
- 说明模型还有学习空间，但训练停止了

#### 2. **模型容量不足**
```python
--lora_r 8              # Rank 太小
--lora_alpha 16         # 对应的 scaling 也小
```

**影响：**
- LoRA 矩阵太小，无法充分适应新任务
- 建议至少 `lora_r=16`

#### 3. **数据集特点**
- 只有 3 个类别（任务相对简单）
- Zero-shot 已经 50%（说明预训练模型已经有一定能力）
- 训练集只有 1483 张（相对较小）

#### 4. **类别不平衡**
```
Potato___Early_blight:  ~1000 张
Potato___Late_blight:   ~1000 张
Potato___healthy:       ~152 张  ❌ 严重不平衡
```

虽然使用了 `--use_weighted_sampler`，但样本量差距太大。

---

## 改进建议

### 🚀 方案 1：改进训练超参数（推荐）

```bash
python train_qwen25vl_classifier.py \
  --model_name /root/autodl-tmp/Qwen2.5-VL-3B-Instruct \
  --train_dir /root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/train \
  --val_dir /root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/val \
  --label_map /root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/label2id.json \
  --display_label_map /root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/display_labels.json \
  --output_dir /root/PlantVillage_full/qwen25vl_cls_project/outputs/lora_potato_v2 \
  --epochs 5 \              # ✅ 增加到 5 个 epoch
  --batch_size 2 \          # ✅ 增加 batch size
  --grad_accum 8 \          # ✅ 有效 batch_size = 16
  --lr 2e-4 \               # ✅ 提高学习率 20 倍
  --lora_r 16 \             # ✅ 增加 LoRA rank
  --lora_alpha 32 \         # ✅ 对应调整 alpha
  --lora_dropout 0.05 \
  --warmup_ratio 0.1 \      # ✅ 更长的预热
  --logging_steps 10 \
  --save_steps 50 \
  --eval_steps 50 \
  --use_weighted_sampler
```

**预期效果：**
- 准确率提升到 **65-75%**
- 训练时间：约 1 小时

---

### 🚀 方案 2：数据增强

```python
# 在 prepare_data.py 中添加数据增强
from torchvision import transforms

augmentation = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
])

# 对少数类（Healthy）进行过采样
# 将 152 张增强到 ~500 张
```

---

### 🚀 方案 3：使用更多类别

```bash
# 使用完整的 PlantVillage 数据集（38 个类别）
python prepare_data.py \
  --dataset_root /root/PlantVillage_full \
  --raw_type color \
  --class_mode recommended_full \  # 使用推荐的 28 个类别
  --output_dir /root/PlantVillage_full/qwen25vl_cls_project/data/pv_full \
  --val_ratio 0.1 \
  --seed 42
```

**优势：**
- 更多样化的数据
- 模型学到更通用的特征
- 更有挑战性的任务

---

### 🚀 方案 4：分析每个类别的性能

```bash
# 使用新的分析脚本
python analyze_results.py \
  --zeroshot /root/PlantVillage_full/qwen25vl_cls_project/outputs/pred_test_potato_zeroshot.jsonl \
  --finetuned /root/PlantVillage_full/qwen25vl_cls_project/outputs/pred_test_potato_lora.jsonl \
  --test_dir /root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/test \
  --output comparison_results.csv
```

**输出示例：**
```
类别                          Zero-shot    Fine-tuned    提升
Potato___Early_blight        45.2%        62.3%         +17.1%  ✅
Potato___Late_blight         58.7%        65.4%         +6.7%   ✅
Potato___healthy             42.1%        28.9%         -13.2%  ❌
```

这样可以看出哪些类别改进了，哪些退化了。

---

## 📊 监控训练过程

### 查看训练日志
```bash
# 查看 loss 曲线
cat outputs/lora_potato/trainer_state.json | grep loss

# 查看学习率变化
cat outputs/lora_potato/trainer_state.json | grep learning_rate
```

### 使用 TensorBoard（可选）
```python
# 在 TrainingArguments 中添加
report_to=["tensorboard"]

# 启动 TensorBoard
tensorboard --logdir outputs/lora_potato
```

---

## 🎯 预期效果

### 改进后的预期结果

| 配置 | 准确率 | 训练时间 |
|------|--------|----------|
| 原始配置 | 53.68% | 18 分钟 |
| 方案 1（推荐） | **65-75%** | 1 小时 |
| 方案 1 + 方案 2 | **70-80%** | 1.5 小时 |
| 方案 3（全类别） | **75-85%** | 3 小时 |

---

## 🔧 故障排除

### 常见问题

#### 1. OOM (Out of Memory)
```bash
# 减小 batch_size
--batch_size 1 \
--grad_accum 16

# 或启用 4bit 量化
--use_4bit
```

#### 2. 训练太慢
```bash
# 增加 batch_size
--batch_size 4 \
--grad_accum 4

# 减少 logging
--logging_steps 50
```

#### 3. Loss 不下降
```bash
# 检查学习率
--lr 2e-4  # 不要太小

# 检查 warmup
--warmup_ratio 0.1  # 不要太短
```

---

## 📚 参考资料

- [Qwen2.5-VL 官方文档](https://github.com/QwenLM/Qwen2.5-VL)
- [LoRA 论文](https://arxiv.org/abs/2106.09685)
- [PlantVillage 数据集](https://github.com/spMohanty/PlantVillage-Dataset)

---

## 💡 总结

### 你当前的问题
1. ✅ 训练流程正确
2. ✅ 代码实现正确
3. ❌ 训练超参数不够好
4. ❌ 训练轮数太少

### 下一步行动
1. 使用 `train_improved.sh` 重新训练
2. 使用 `analyze_results.py` 分析每个类别的性能
3. 根据分析结果调整策略

### 关键要点
- **Epochs**: 至少 3-5 轮
- **Learning Rate**: 2e-4 或 1e-4
- **LoRA Rank**: 16 或 32
- **监控**: 每个类别的准确率，不只是总体准确率
