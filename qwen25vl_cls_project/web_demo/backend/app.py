"""
FastAPI backend for Potato Disease Classification Demo
Uses Qwen2.5-VL-3B-Instruct + LoRA for disease detection and QA
"""
import argparse
import io
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

# ── Constants ──────────────────────────────────────────────────────────────────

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

QA_SYSTEM_PROMPT = (
    "你是一个专业的马铃薯病害诊断专家助手。"
    "你可以根据叶片图像和之前的检测结果，回答用户关于马铃薯病害的问题。"
    "请用中文回答，语言简洁专业，提供实用的农业建议。"
    "如果用户问的问题与马铃薯病害无关，请礼貌地引导回主题。"
)

DISEASE_INFO = {
    "Potato___Early_blight": {
        "name_zh": "马铃薯早疫病",
        "name_en": "Potato Early Blight",
        "pathogen": "链格孢菌 (Alternaria solani)",
        "symptoms": [
            "叶片出现同心轮纹状暗褐色病斑",
            "病斑多从下部老叶开始，逐渐向上蔓延",
            "严重时叶片枯黄脱落",
            "茎部和块茎也可受害",
        ],
        "conditions": "高温高湿环境（24-29°C），氮肥不足时易发",
        "prevention": [
            "选用抗病品种",
            "合理密植，保证通风透光",
            "增施磷钾肥，提高植株抗性",
            "发病初期喷施代森锰锌、百菌清等保护性杀菌剂",
            "及时清除病残体，减少初侵染源",
        ],
        "severity": "中等",
        "color": "#F59E0B",
    },
    "Potato___Late_blight": {
        "name_zh": "马铃薯晚疫病",
        "name_en": "Potato Late Blight",
        "pathogen": "致病疫霉 (Phytophthora infestans)",
        "symptoms": [
            "叶片出现水渍状暗绿色病斑",
            "湿度大时病斑背面出现白色霉层",
            "病斑迅速扩大，叶片变褐枯死",
            "茎部出现褐色条斑",
            "块茎表面出现褐色凹陷斑",
        ],
        "conditions": "冷凉潮湿环境（15-22°C），连续阴雨天气易流行",
        "prevention": [
            "选用抗病品种（如中薯系列）",
            "合理轮作，避免连作",
            "控制田间湿度，及时排水",
            "发病初期喷施甲霜灵·锰锌、霜脲氰等药剂",
            "发现中心病株及时拔除销毁",
            "适时收获，避免在潮湿条件下收获",
        ],
        "severity": "高（历史上曾造成爱尔兰大饥荒）",
        "color": "#EF4444",
    },
    "Potato___healthy": {
        "name_zh": "健康马铃薯叶片",
        "name_en": "Healthy Potato Leaf",
        "pathogen": "无",
        "symptoms": [
            "叶片颜色均匀翠绿",
            "无明显病斑或异常",
            "叶片完整，边缘无焦枯",
        ],
        "conditions": "良好的生长环境",
        "prevention": [
            "继续保持良好的田间管理",
            "定期巡田观察",
            "合理施肥灌溉",
            "预防性喷施保护性杀菌剂",
        ],
        "severity": "无病害",
        "color": "#10B981",
    },
}

# ── Global State ───────────────────────────────────────────────────────────────

model = None
processor = None
label_names: List[str] = []
display_names: List[str] = []
display_map: Dict[str, str] = {}
_current_image: Optional[Image.Image] = None  # cache for QA

# ── FastAPI App ────────────────────────────────────────────────────────────────

app = FastAPI(title="马铃薯病害智能识别系统", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Utility Functions ──────────────────────────────────────────────────────────


def softmax(scores: List[float]) -> List[float]:
    x = np.array(scores, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    s = e.sum()
    if s == 0:
        return [0.0] * len(scores)
    return (e / s).tolist()


@torch.no_grad()
def score_label(
    image: Image.Image,
    prompt_messages: list,
    label: str,
    prefix_len: int,
) -> float:
    global model, processor
    full_messages = prompt_messages + [{"role": "assistant", "content": label}]
    full_text = processor.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )
    inputs = processor(
        text=[full_text], images=[image], padding=True, return_tensors="pt"
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    outputs = model(**inputs)
    logits = outputs.logits[:, :-1, :]
    target = inputs["input_ids"][:, 1:]
    token_logp = (
        torch.log_softmax(logits, dim=-1)
        .gather(-1, target.unsqueeze(-1))
        .squeeze(-1)
    )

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


def classify_image(image: Image.Image) -> dict:
    global model, processor, label_names, display_names, display_map

    t0 = time.time()
    label_block = "\n".join([f"- {x}" for x in display_names])
    user_prompt = USER_PROMPT_TEMPLATE.format(label_block=label_block)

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

    prompt_text = processor.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    prompt_inputs = processor(
        text=[prompt_text], images=[image], padding=True, return_tensors="pt"
    )
    prefix_len = int(prompt_inputs["attention_mask"][0].sum().item())

    scores = [
        score_label(image, prompt_messages, lbl, prefix_len)
        for lbl in display_names
    ]
    probs = softmax(scores)

    order = np.argsort(-np.array(probs)).tolist()
    elapsed = time.time() - t0

    results = []
    for idx in order:
        results.append(
            {
                "label": label_names[idx],
                "display_label": display_names[idx],
                "probability": round(float(probs[idx]) * 100, 2),
                "disease_info": DISEASE_INFO.get(label_names[idx], {}),
            }
        )

    return {
        "prediction": results[0],
        "all_results": results,
        "inference_time": round(elapsed, 2),
    }


@torch.no_grad()
def generate_qa_response(
    image: Optional[Image.Image],
    question: str,
    detection_context: str,
    history: list,
) -> str:
    global model, processor

    messages = [{"role": "system", "content": QA_SYSTEM_PROMPT}]

    # Add history (last 4 rounds)
    for h in history[-4:]:
        messages.append({"role": "user", "content": h.get("user", "")})
        messages.append({"role": "assistant", "content": h.get("assistant", "")})

    context_text = ""
    if detection_context:
        context_text = f"[检测结果上下文] {detection_context}\n\n"
    context_text += f"用户提问：{question}"

    if image is not None:
        user_content = [
            {"type": "image", "image": image},
            {"type": "text", "text": context_text},
        ]
    else:
        user_content = context_text

    messages.append({"role": "user", "content": user_content})

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    if image is not None:
        inputs = processor(
            text=[text], images=[image], padding=True, return_tensors="pt"
        )
    else:
        inputs = processor(text=[text], padding=True, return_tensors="pt")

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    generated = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )

    input_len = inputs["input_ids"].shape[1]
    output_ids = generated[0][input_len:]
    response = processor.tokenizer.decode(output_ids, skip_special_tokens=True)
    return response.strip()


# ── API Endpoints ──────────────────────────────────────────────────────────────


@app.get("/api/health")
async def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/api/disease_info")
async def get_disease_info():
    return JSONResponse(content=DISEASE_INFO)


@app.post("/api/detect")
async def detect(file: UploadFile = File(...)):
    global _current_image
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        _current_image = image
        result = classify_image(image)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat")
async def chat(
    message: str = Form(...),
    detection_result: str = Form(default=""),
    history: str = Form(default="[]"),
    use_image: str = Form(default="true"),
):
    global _current_image
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    try:
        hist = json.loads(history) if history else []
        image = _current_image if use_image.lower() == "true" else None

        response = generate_qa_response(
            image=image,
            question=message,
            detection_context=detection_result,
            history=hist,
        )
        return JSONResponse(content={"reply": response})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Model Loading ──────────────────────────────────────────────────────────────


def load_model(
    model_name: str,
    lora_path: str,
    label_map_path: str,
    display_label_map_path: str,
):
    global model, processor, label_names, display_names, display_map

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    # Load labels
    data = json.loads(Path(label_map_path).read_text(encoding="utf-8"))
    id2label = {int(v): k for k, v in data.items()}
    label_names = [id2label[i] for i in sorted(id2label.keys())]

    if display_label_map_path and Path(display_label_map_path).exists():
        ddata = json.loads(
            Path(display_label_map_path).read_text(encoding="utf-8")
        )
        display_map = {k: ddata[k] for k in label_names}
    else:
        display_map = {k: k for k in label_names}
    display_names = [display_map[x] for x in label_names]

    # Load model
    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)

    print(f"[Loading] Model:  {model_name}")
    print(f"[Loading] LoRA:   {lora_path}")
    print(f"[Loading] dtype:  {dtype}")
    print(f"[Loading] Labels: {label_names}")

    _model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        dtype=dtype,
        device_map="auto" if use_cuda else None,
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(
        model_name, trust_remote_code=True, use_fast=False
    )

    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    if lora_path and Path(lora_path).exists():
        from peft import PeftModel

        _model = PeftModel.from_pretrained(_model, lora_path)
        _model = _model.merge_and_unload()
        print("[LoRA] merged and unloaded")

    _model.eval()
    model = _model
    print(f"[Ready] Model loaded on {model.device}")


# ── Entry Point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Potato Disease Classification API")
    parser.add_argument(
        "--model_name",
        type=str,
        default="/root/autodl-tmp/Qwen2.5-VL-3B-Instruct",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default="/root/PlantVillage_full/qwen25vl_cls_project/outputs/lora_potato_v2/checkpoint-250",
    )
    parser.add_argument(
        "--label_map",
        type=str,
        default="/root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/label2id.json",
    )
    parser.add_argument(
        "--display_label_map",
        type=str,
        default="/root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/display_labels.json",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument(
        "--static_dir",
        type=str,
        default="",
        help="Path to built frontend static files (optional)",
    )
    args = parser.parse_args()

    load_model(args.model_name, args.lora_path, args.label_map, args.display_label_map)

    if args.static_dir and Path(args.static_dir).is_dir():
        app.mount("/", StaticFiles(directory=args.static_dir, html=True), name="static")
        print(f"[Static] Serving frontend from {args.static_dir}")

    uvicorn.run(app, host=args.host, port=args.port)
