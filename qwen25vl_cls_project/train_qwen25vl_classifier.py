import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"}

SYSTEM_PROMPT = (
    "You are a plant disease classification assistant. "
    "Given one leaf image, choose exactly one label from candidates."
)

USER_PROMPT_TEMPLATE = (
    "Classify this leaf image.\n"
    "Choose exactly one label from the candidate list below.\n"
    "Return only the exact label text, no extra words.\n\n"
    "Candidate labels:\n{label_block}"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_label_names(label_map_path: Path) -> List[str]:
    data = json.loads(label_map_path.read_text(encoding="utf-8"))
    if not data:
        raise ValueError("label map is empty")

    id2label = {int(v): k for k, v in data.items()}
    return [id2label[i] for i in sorted(id2label.keys())]

def load_display_map(label_names: List[str], display_label_map_path: Optional[Path]) -> Dict[str, str]:
    if not display_label_map_path:
        return {label: label for label in label_names}
    data = json.loads(display_label_map_path.read_text(encoding="utf-8"))
    display_map: Dict[str, str] = {}
    missing = []
    for label in label_names:
        if label not in data:
            missing.append(label)
        else:
            display_map[label] = data[label]
    if missing:
        raise ValueError(f"display_label_map missing labels: {missing}")
    return display_map

def list_images(split_dir: Path) -> List[Dict[str, str]]:
    rows = []
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name
        for img_path in sorted(class_dir.rglob("*")):
            if img_path.is_file() and img_path.suffix in IMAGE_EXTS:
                rows.append({"image_path": str(img_path), "label": label})
    return rows


class PlantVillageDataset(Dataset):
    def __init__(self, split_dir: Path):
        self.samples = list_images(split_dir)
        if not self.samples:
            raise RuntimeError(f"No images found in: {split_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        return self.samples[idx]

    def make_weighted_sampler(self) -> WeightedRandomSampler:
        counts = Counter(s["label"] for s in self.samples)
        weight_per_class = {cls: 1.0 / cnt for cls, cnt in counts.items()}
        weights = [weight_per_class[s["label"]] for s in self.samples]
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


class QwenClassificationCollator:
    def __init__(self, processor, label_names: List[str], display_map: Dict[str, str], max_length: int):
        self.processor = processor
        self.label_names = label_names
        self.display_map = display_map
        self.max_length = max_length
        self.user_prompt = USER_PROMPT_TEMPLATE.format(
            label_block="\n".join([f"- {display_map[x]}" for x in label_names])
        )

    def _load_image(self, path: str) -> Image.Image:
        try:
            return Image.open(path).convert("RGB")
        except Exception:
            return Image.new("RGB", (448, 448), color=(0, 0, 0))

    def _build_prompt_messages(self, image: Image.Image) -> List[Dict]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.user_prompt},
                ],
            },
        ]

    def __call__(self, batch: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        images = []
        prompt_texts = []
        full_texts = []

        for sample in batch:
            image = self._load_image(sample["image_path"])
            label = sample["label"]
            display_label = self.display_map[label]

            prompt_messages = self._build_prompt_messages(image)
            full_messages = prompt_messages + [{"role": "assistant", "content": display_label}]

            prompt_text = self.processor.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            full_text = self.processor.apply_chat_template(
                full_messages,
                tokenize=False,
                add_generation_prompt=False,
            )

            images.append(image)
            prompt_texts.append(prompt_text)
            full_texts.append(full_text)

        full_inputs = self.processor(
            text=full_texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        prompt_inputs = self.processor(
            text=prompt_texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        labels = full_inputs["input_ids"].clone()

        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        prompt_lens = prompt_inputs["attention_mask"].sum(dim=1).tolist()
        for i, plen in enumerate(prompt_lens):
            labels[i, : int(plen)] = -100

        full_inputs["labels"] = labels
        return full_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finetune Qwen2.5-VL for PlantVillage multiclass classification.")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--train_dir", type=str, required=True)
    parser.add_argument("--val_dir", type=str, default="")
    parser.add_argument("--label_map", type=str, required=True)
    parser.add_argument("--display_label_map", type=str, default="")
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--use_weighted_sampler", action="store_true", default=False)

    parser.add_argument("--use_4bit", action="store_true", default=True)
    parser.add_argument("--no_4bit", action="store_false", dest="use_4bit")
    parser.add_argument("--freeze_vision_encoder", action="store_true", default=True)
    parser.add_argument("--no_freeze_vision_encoder", action="store_false", dest="freeze_vision_encoder")

    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_total_limit", type=int, default=2, help="Maximum number of checkpoints to keep (default: 2, set to -1 for unlimited)")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_dir = Path(args.train_dir)
    val_dir = Path(args.val_dir) if args.val_dir else None
    label_map_path = Path(args.label_map)
    display_label_map_path = Path(args.display_label_map) if args.display_label_map else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    label_names = load_label_names(label_map_path)
    print(f"[Labels] {len(label_names)} classes")
    display_map = load_display_map(label_names, display_label_map_path)

    train_dataset = PlantVillageDataset(train_dir)
    eval_dataset = PlantVillageDataset(val_dir) if (val_dir and val_dir.exists()) else None

    print(f"[Train] {len(train_dataset)} samples")
    if eval_dataset is not None:
        print(f"[Val] {len(eval_dataset)} samples")

    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        Qwen2_5_VLForConditionalGeneration,
        Trainer,
        TrainingArguments,
    )

    class WeightedTrainer(Trainer):
        def _get_train_sampler(self, *args, **kwargs):
            if args and hasattr(args[0], '__class__') and args[0].__class__.__name__ == 'PlantVillageDataset':
                dataset = args[0]
            else:
                dataset = self.train_dataset
            
            if self.args.local_rank == -1 and isinstance(dataset, PlantVillageDataset):
                return dataset.make_weighted_sampler()
            return super()._get_train_sampler(*args, **kwargs)

    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)

    quant_config = None
    if args.use_4bit:
        try:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        except Exception:
            print("[Warning] bitsandbytes not available, disabling 4bit quantization")
            args.use_4bit = False

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        dtype=dtype,
        quantization_config=quant_config,
        device_map="auto" if use_cuda else None,
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True, use_fast=False)

    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    processor.tokenizer.padding_side = "right"

    if args.freeze_vision_encoder and hasattr(model, "visual"):
        for param in model.visual.parameters():
            param.requires_grad = False
        print("[Vision] visual encoder frozen")

    if args.use_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model)

    from peft import LoraConfig, TaskType, get_peft_model

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    model.config.use_cache = False

    collator = QwenClassificationCollator(
        processor=processor,
        label_names=label_names,
        display_map=display_map,
        max_length=args.max_length,
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(1, args.batch_size),
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        eval_strategy="steps" if eval_dataset is not None else "no",
        save_strategy="steps",
        save_total_limit=None if args.save_total_limit == -1 else args.save_total_limit,
        bf16=use_bf16,
        fp16=(use_cuda and not use_bf16),
        remove_unused_columns=False,
        dataloader_num_workers=args.num_workers,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if args.use_4bit else "adamw_torch",
        report_to=[],
        lr_scheduler_type="cosine",
        seed=args.seed,
    )

    trainer_cls = WeightedTrainer if args.use_weighted_sampler else Trainer
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
    )

    trainer.train()

    final_dir = output_dir / "checkpoint-final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))

    (output_dir / "train_config.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"[Done] saved to: {final_dir}")


if __name__ == "__main__":
    main()
