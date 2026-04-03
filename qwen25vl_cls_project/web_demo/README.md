# 马铃薯病害智能识别系统 — Web Demo

基于 **Qwen2.5-VL-3B-Instruct + LoRA** 的马铃薯病害识别 Web 演示系统。

## 功能

- **病害检测**: 上传马铃薯叶片图像，实时识别 Early Blight / Late Blight / Healthy
- **智能问答**: 基于检测结果与 VLM 模型对话，获取专业病害分析与防治建议
- **研究展示**: 展示实验参数、训练策略、数据集信息与分类结果

## 项目结构

```
web_demo/
├── backend/
│   ├── app.py              # FastAPI 后端（模型推理 + QA）
│   └── requirements.txt
├── frontend/
│   ├── package.json
│   ├── vite.config.js
│   ├── tailwind.config.js
│   ├── postcss.config.js
│   ├── index.html
│   └── src/
│       ├── main.jsx
│       ├── index.css
│       └── App.jsx
└── README.md
```

## 部署步骤 (AutoDL)

### 1. 安装后端依赖

```bash
cd ~/PlantVillage_full/qwen25vl_cls_project/web_demo/backend
pip install fastapi uvicorn[standard] python-multipart
```

> torch / transformers / peft 等已在训练环境中安装过，无需重复安装。

### 2. 启动后端服务

```bash
cd ~/PlantVillage_full/qwen25vl_cls_project/web_demo/backend

python app.py \
  --model_name /root/autodl-tmp/Qwen2.5-VL-3B-Instruct \
  --lora_path /root/PlantVillage_full/qwen25vl_cls_project/outputs/lora_potato_v2/checkpoint-250 \
  --label_map /root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/label2id.json \
  --display_label_map /root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/display_labels.json \
  --port 6006
```

> AutoDL 默认开放 6006 端口，可通过"自定义服务"访问。

### 3. 前端开发模式（本地）

```bash
cd web_demo/frontend
npm install
npm run dev
```

> 开发模式下 Vite 会自动将 `/api` 请求代理到 `localhost:6006`。

### 4. 构建前端并部署

```bash
cd web_demo/frontend
npm run build
```

构建产物在 `frontend/dist/` 目录。上传到 AutoDL 后，启动后端时指定静态目录：

```bash
python app.py \
  --model_name /root/autodl-tmp/Qwen2.5-VL-3B-Instruct \
  --lora_path /root/PlantVillage_full/qwen25vl_cls_project/outputs/lora_potato_v2/checkpoint-250 \
  --label_map /root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/label2id.json \
  --display_label_map /root/PlantVillage_full/qwen25vl_cls_project/data/pv_potato/display_labels.json \
  --port 6006 \
  --static_dir /root/PlantVillage_full/qwen25vl_cls_project/web_demo/frontend/dist
```

此时访问 `http://<autodl-ip>:6006` 即可同时使用前端界面和后端 API。

## API 接口

| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/health` | GET | 服务健康检查 |
| `/api/disease_info` | GET | 获取病害知识库 |
| `/api/detect` | POST | 上传图像进行病害检测 |
| `/api/chat` | POST | 智能问答（结合检测结果） |

### POST /api/detect

- **请求**: `multipart/form-data`, 字段 `file` (图像文件)
- **响应**: `{ prediction: {...}, all_results: [...], inference_time: 1.23 }`

### POST /api/chat

- **请求**: `multipart/form-data`
  - `message`: 用户问题
  - `detection_result`: 检测上下文（可选）
  - `history`: JSON 格式对话历史（可选）
  - `use_image`: "true" / "false"
- **响应**: `{ reply: "..." }`
