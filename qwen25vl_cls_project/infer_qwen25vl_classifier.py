import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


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


def load_label_names(label_map: Path) -> List[str]:
    data = json.loads(label_map.read_text(encoding="utf-8"))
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


def collect_images(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    out = []
    for p in sorted(path.rglob("*")):
        if p.is_file() and p.suffix in IMAGE_EXTS:
            out.append(p)
    return out


def build_prompt(label_names: List[str]) -> str:
    label_block = "\n".join([f"- {x}" for x in label_names])
    return USER_PROMPT_TEMPLATE.format(label_block=label_block)


def softmax(scores: List[float]) -> List[float]:
    x = np.array(scores, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    s = e.sum()
    if s == 0:
        return [0.0 for _ in scores]
    return (e / s).tolist()


@torch.no_grad()
def score_label(model, processor, image: Image.Image, prompt_messages: List[Dict], label: str, prefix_len: int) -> float:
    full_messages = prompt_messages + [{"role": "assistant", "content": label}]
    full_text = processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)

    inputs = processor(text=[full_text], images=[image], padding=True, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    outputs = model(**inputs)
    logits = outputs.logits[:, :-1, :]
    target = inputs["input_ids"][:, 1:]

    token_logp = torch.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)

    valid = torch.ones_like(target, dtype=torch.bool)
    start = max(prefix_len - 1, 0)
    valid[:, :start] = False

    pad_id = processor.tokenizer.pad_token_id
    if pad_id is not None:
        valid &= target != pad_id

    valid_count = int(valid.sum().item())
    if valid_count <= 0:
        return -1e9

    return float((token_logp[valid].sum() / valid_count).item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer PlantVillage classes with Qwen2.5-VL classifier.")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--lora_path", type=str, default="")
    parser.add_argument("--merge_lora", action="store_true", default=True)

    parser.add_argument("--label_map", type=str, required=True)
    parser.add_argument("--display_label_map", type=str, default="")
    parser.add_argument("--image_or_dir", type=str, required=True)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--output", type=str, required=True)

    parser.add_argument("--use_4bit", action="store_true", default=False)
    parser.add_argument("--no_4bit", action="store_false", dest="use_4bit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    label_names = load_label_names(Path(args.label_map))
    display_label_map_path = Path(args.display_label_map) if args.display_label_map else None
    display_map = load_display_map(label_names, display_label_map_path)
    display_names = [display_map[x] for x in label_names]
    input_paths = collect_images(Path(args.image_or_dir))
    if not input_paths:
        raise RuntimeError("No input images found")

    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)

    quant_config = None
    if args.use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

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

    if args.lora_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.lora_path)
        if args.merge_lora:
            model = model.merge_and_unload()

    model.eval()

    user_prompt = build_prompt(display_names)

    rows = []
    for img_path in tqdm(input_paths, desc="Infer"):
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (448, 448), color=(0, 0, 0))

        prompt_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]

        prompt_text = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        prompt_inputs = processor(text=[prompt_text], images=[image], padding=True, return_tensors="pt")
        prefix_len = int(prompt_inputs["attention_mask"][0].sum().item())

        scores = [score_label(model, processor, image, prompt_messages, lbl, prefix_len) for lbl in display_names]
        probs = softmax(scores)

        order = np.argsort(-np.array(probs)).tolist()
        topk_idx = order[: max(1, args.topk)]
        pred_idx = topk_idx[0]

        row = {
            "image": str(img_path),
            "pred_label": label_names[pred_idx],
            "pred_display_label": display_names[pred_idx],
            "pred_score": float(probs[pred_idx]),
            "topk_labels": [label_names[i] for i in topk_idx],
            "topk_display_labels": [display_names[i] for i in topk_idx],
            "topk_scores": [float(probs[i]) for i in topk_idx],
        }
        rows.append(row)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_path = output_path.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "pred_label",
                "pred_display_label",
                "pred_score",
                "topk_labels",
                "topk_display_labels",
                "topk_scores",
            ],
        )
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    "image": row["image"],
                    "pred_label": row["pred_label"],
                    "pred_display_label": row["pred_display_label"],
                    "pred_score": row["pred_score"],
                    "topk_labels": "|".join(row["topk_labels"]),
                    "topk_display_labels": "|".join(row["topk_display_labels"]),
                    "topk_scores": "|".join([f"{x:.6f}" for x in row["topk_scores"]]),
                }
            )

    print(f"[Done] jsonl: {output_path}")
    print(f"[Done] csv:   {csv_path}")


if __name__ == "__main__":
    main()
