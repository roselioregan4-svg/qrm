import { useState, useRef, useEffect, useCallback } from "react";
import axios from "axios";
import {
  Upload,
  Send,
  Leaf,
  AlertTriangle,
  CheckCircle2,
  ShieldAlert,
  FlaskConical,
  Brain,
  Database,
  BarChart3,
  Settings2,
  Sparkles,
  ImageIcon,
  MessageCircle,
  ChevronDown,
  Loader2,
  RefreshCw,
  Info,
  Bug,
  Sprout,
  Microscope,
  X,
} from "lucide-react";

const API_BASE = "";

// ═══════════════════════════════════════════════════════════════════════════════
// DISEASE KNOWLEDGE (fallback if API unavailable)
// ═══════════════════════════════════════════════════════════════════════════════

const DISEASE_DB = {
  Potato___Early_blight: {
    name_zh: "马铃薯早疫病",
    name_en: "Potato Early Blight",
    pathogen: "链格孢菌 (Alternaria solani)",
    severity: "中等",
    color: "#F59E0B",
    colorClass: "amber",
    icon: "AlertTriangle",
    symptoms: [
      "叶片出现同心轮纹状暗褐色病斑",
      "病斑多从下部老叶开始，逐渐向上蔓延",
      "严重时叶片枯黄脱落",
      "茎部和块茎也可受害",
    ],
    prevention: [
      "选用抗病品种",
      "合理密植，保证通风透光",
      "增施磷钾肥，提高植株抗性",
      "发病初期喷施代森锰锌、百菌清等保护性杀菌剂",
      "及时清除病残体，减少初侵染源",
    ],
  },
  Potato___Late_blight: {
    name_zh: "马铃薯晚疫病",
    name_en: "Potato Late Blight",
    pathogen: "致病疫霉 (Phytophthora infestans)",
    severity: "高（历史上曾造成爱尔兰大饥荒）",
    color: "#EF4444",
    colorClass: "red",
    icon: "ShieldAlert",
    symptoms: [
      "叶片出现水渍状暗绿色病斑",
      "湿度大时病斑背面出现白色霉层",
      "病斑迅速扩大，叶片变褐枯死",
      "茎部出现褐色条斑",
      "块茎表面出现褐色凹陷斑",
    ],
    prevention: [
      "选用抗病品种（如中薯系列）",
      "合理轮作，避免连作",
      "控制田间湿度，及时排水",
      "发病初期喷施甲霜灵·锰锌、霜脲氰等药剂",
      "发现中心病株及时拔除销毁",
    ],
  },
  Potato___healthy: {
    name_zh: "健康马铃薯叶片",
    name_en: "Healthy Potato Leaf",
    pathogen: "无",
    severity: "无病害",
    color: "#10B981",
    colorClass: "emerald",
    icon: "CheckCircle2",
    symptoms: ["叶片颜色均匀翠绿", "无明显病斑或异常", "叶片完整，边缘无焦枯"],
    prevention: [
      "继续保持良好的田间管理",
      "定期巡田观察",
      "合理施肥灌溉",
      "预防性喷施保护性杀菌剂",
    ],
  },
};

const QUICK_QUESTIONS = [
  "这个病害的发病原因是什么？",
  "推荐使用什么药剂防治？",
  "这个病害会传染给其他植株吗？",
  "请给出详细的防治方案",
  "如何从外观区分早疫病和晚疫病？",
  "这种情况严重吗？需要立即处理吗？",
];

const RESEARCH_INFO = {
  model: {
    title: "基础模型",
    icon: Brain,
    items: [
      { label: "模型", value: "Qwen2.5-VL-3B-Instruct" },
      { label: "参数量", value: "3B" },
      { label: "类型", value: "视觉语言模型 (VLM)" },
      { label: "微调方式", value: "LoRA" },
    ],
  },
  training: {
    title: "训练策略",
    icon: Settings2,
    items: [
      { label: "LoRA Rank", value: "16" },
      { label: "LoRA Alpha", value: "32" },
      { label: "学习率", value: "1e-5" },
      { label: "优化器", value: "AdamW" },
      { label: "调度器", value: "余弦退火" },
      { label: "Batch Size", value: "2" },
      { label: "梯度累积", value: "8" },
      { label: "权重衰减", value: "0.01" },
    ],
  },
  dataset: {
    title: "数据集",
    icon: Database,
    items: [
      { label: "来源", value: "PlantVillage" },
      { label: "类别", value: "3 类" },
      { label: "训练集", value: "1,483 张" },
      { label: "验证集", value: "261 张" },
      { label: "测试集", value: "408 张" },
      { label: "采样策略", value: "加权随机采样" },
    ],
  },
  results: {
    title: "实验结果",
    icon: BarChart3,
    items: [
      { label: "整体准确率", value: "90.20%" },
      { label: "Early Blight 召回率", value: "98.17%" },
      { label: "Late Blight 召回率", value: "83.96%" },
      { label: "Healthy 召回率", value: "90.63%" },
      { label: "分类方式", value: "对数似然评分" },
    ],
  },
};

// ═══════════════════════════════════════════════════════════════════════════════
// HELPER COMPONENTS
// ═══════════════════════════════════════════════════════════════════════════════

function SeverityIcon({ label }) {
  if (label.includes("Early_blight"))
    return <AlertTriangle className="w-5 h-5 text-amber-500" />;
  if (label.includes("Late_blight"))
    return <ShieldAlert className="w-5 h-5 text-red-500" />;
  return <CheckCircle2 className="w-5 h-5 text-emerald-500" />;
}

function ProbabilityBar({ result, rank }) {
  const info = DISEASE_DB[result.label] || {};
  const barColor =
    info.colorClass === "amber"
      ? "bg-amber-500"
      : info.colorClass === "red"
        ? "bg-red-500"
        : "bg-emerald-500";
  const bgColor =
    info.colorClass === "amber"
      ? "bg-amber-50"
      : info.colorClass === "red"
        ? "bg-red-50"
        : "bg-emerald-50";

  return (
    <div
      className={`p-3 rounded-xl ${rank === 0 ? bgColor : "bg-slate-50"} transition-all duration-300`}
    >
      <div className="flex items-center justify-between mb-1.5">
        <div className="flex items-center gap-2">
          <SeverityIcon label={result.label} />
          <span
            className={`font-semibold text-sm ${rank === 0 ? "text-slate-900" : "text-slate-500"}`}
          >
            {info.name_zh || result.display_label}
          </span>
          {rank === 0 && (
            <span className="text-[10px] bg-emerald-600 text-white px-1.5 py-0.5 rounded-full font-bold">
              TOP
            </span>
          )}
        </div>
        <span
          className={`font-bold text-sm tabular-nums ${rank === 0 ? "text-slate-900" : "text-slate-400"}`}
        >
          {result.probability.toFixed(1)}%
        </span>
      </div>
      <div className="w-full h-2.5 bg-white/80 rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full prob-bar ${barColor} ${rank === 0 ? "opacity-100" : "opacity-40"}`}
          style={{ width: `${result.probability}%` }}
        />
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════════
// HEADER
// ═══════════════════════════════════════════════════════════════════════════════

function Header() {
  return (
    <header className="relative overflow-hidden bg-gradient-to-r from-emerald-700 via-emerald-600 to-teal-600">
      {/* Decorative circles */}
      <div className="absolute inset-0 overflow-hidden pointer-events-none">
        <div className="absolute -top-20 -right-20 w-64 h-64 bg-white/5 rounded-full" />
        <div className="absolute -bottom-10 -left-10 w-48 h-48 bg-white/5 rounded-full" />
        <div className="absolute top-1/2 left-1/3 w-32 h-32 bg-white/3 rounded-full" />
      </div>

      <div className="relative max-w-7xl mx-auto px-6 py-8">
        <div className="flex items-center gap-4 mb-3">
          <div className="p-2.5 bg-white/15 rounded-xl backdrop-blur-sm">
            <Leaf className="w-7 h-7 text-emerald-100" />
          </div>
          <div>
            <h1 className="text-2xl md:text-3xl font-bold text-white tracking-tight">
              马铃薯病害智能识别系统
            </h1>
            <p className="text-emerald-100/80 text-sm mt-0.5">
              Potato Disease Classification via Instruction-Tuned Vision-Language
              Model
            </p>
          </div>
        </div>
        <div className="flex flex-wrap gap-3 mt-4">
          {["Qwen2.5-VL-3B", "LoRA 微调", "生成式分类", "PlantVillage"].map(
            (tag) => (
              <span
                key={tag}
                className="px-3 py-1 bg-white/10 backdrop-blur-sm text-emerald-50 text-xs rounded-full border border-white/10"
              >
                {tag}
              </span>
            )
          )}
        </div>
      </div>
    </header>
  );
}

// ═══════════════════════════════════════════════════════════════════════════════
// IMAGE UPLOAD
// ═══════════════════════════════════════════════════════════════════════════════

function ImageUpload({ imagePreview, onFileSelect, onDetect, detecting }) {
  const [isDragOver, setIsDragOver] = useState(false);
  const inputRef = useRef(null);

  const handleDrop = useCallback(
    (e) => {
      e.preventDefault();
      setIsDragOver(false);
      const file = e.dataTransfer.files[0];
      if (file && file.type.startsWith("image/")) onFileSelect(file);
    },
    [onFileSelect]
  );

  const handleDragOver = useCallback((e) => {
    e.preventDefault();
    setIsDragOver(true);
  }, []);

  return (
    <div className="glass-card p-6">
      <div className="flex items-center gap-2 mb-4">
        <ImageIcon className="w-5 h-5 text-emerald-600" />
        <h2 className="text-lg font-bold text-slate-800">叶片图像</h2>
      </div>

      {!imagePreview ? (
        <div
          className={`
            relative border-2 border-dashed rounded-2xl p-10
            flex flex-col items-center justify-center gap-3 cursor-pointer
            transition-all duration-300 min-h-[320px]
            ${isDragOver
              ? "border-emerald-400 bg-emerald-50/50 scale-[1.01]"
              : "border-slate-200 hover:border-emerald-300 hover:bg-slate-50"
            }
          `}
          onClick={() => inputRef.current?.click()}
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={() => setIsDragOver(false)}
        >
          <div
            className={`p-4 rounded-2xl transition-colors duration-300 ${isDragOver ? "bg-emerald-100" : "bg-slate-100"}`}
          >
            <Upload
              className={`w-10 h-10 ${isDragOver ? "text-emerald-500" : "text-slate-400"}`}
            />
          </div>
          <div className="text-center">
            <p className="text-slate-600 font-medium">
              拖拽图片到此处或{" "}
              <span className="text-emerald-600">点击上传</span>
            </p>
            <p className="text-slate-400 text-sm mt-1">
              支持 JPG / PNG / BMP / WebP 格式
            </p>
          </div>
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              if (e.target.files[0]) onFileSelect(e.target.files[0]);
            }}
          />
        </div>
      ) : (
        <div className="space-y-4">
          <div className="relative group">
            <img
              src={imagePreview}
              alt="uploaded leaf"
              className="w-full h-auto max-h-[400px] object-contain rounded-xl border border-slate-100"
            />
            <button
              className="absolute top-2 right-2 p-1.5 bg-black/40 hover:bg-black/60 rounded-full text-white opacity-0 group-hover:opacity-100 transition-opacity"
              onClick={() => onFileSelect(null)}
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          <button
            className="btn-primary w-full flex items-center justify-center gap-2"
            onClick={onDetect}
            disabled={detecting}
          >
            {detecting ? (
              <>
                <Loader2 className="w-5 h-5 animate-spin" />
                模型推理中...
              </>
            ) : (
              <>
                <Microscope className="w-5 h-5" />
                开始检测
              </>
            )}
          </button>
        </div>
      )}
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════════
// DETECTION RESULT
// ═══════════════════════════════════════════════════════════════════════════════

function DetectionResult({ result }) {
  if (!result) {
    return (
      <div className="glass-card p-6 flex flex-col items-center justify-center min-h-[320px]">
        <div className="p-4 bg-slate-50 rounded-2xl mb-4">
          <FlaskConical className="w-10 h-10 text-slate-300" />
        </div>
        <p className="text-slate-400 text-center">
          上传叶片图像后点击检测
          <br />
          查看识别结果
        </p>
      </div>
    );
  }

  const pred = result.prediction;
  const info = DISEASE_DB[pred.label] || {};

  return (
    <div className="glass-card p-6 animate-fade-in-up">
      {/* Top prediction card */}
      <div className="flex items-center gap-2 mb-4">
        <BarChart3 className="w-5 h-5 text-emerald-600" />
        <h2 className="text-lg font-bold text-slate-800">检测结果</h2>
        {result.inference_time && (
          <span className="ml-auto text-xs text-slate-400">
            {result.inference_time}s
          </span>
        )}
      </div>

      {/* Main prediction */}
      <div
        className="p-4 rounded-2xl mb-4 border-2"
        style={{
          borderColor: info.color || "#10B981",
          backgroundColor: `${info.color || "#10B981"}08`,
        }}
      >
        <div className="flex items-start gap-3">
          <div
            className="p-2 rounded-xl"
            style={{ backgroundColor: `${info.color}20` }}
          >
            <SeverityIcon label={pred.label} />
          </div>
          <div className="flex-1">
            <p className="font-bold text-slate-900 text-lg">
              {info.name_zh || pred.display_label}
            </p>
            <p className="text-slate-500 text-sm">{info.name_en}</p>
            <div className="flex items-center gap-2 mt-2">
              <span className="text-sm text-slate-600">
                置信度:
              </span>
              <span
                className="font-bold text-lg"
                style={{ color: info.color }}
              >
                {pred.probability.toFixed(1)}%
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* All probabilities */}
      <div className="space-y-2 mb-4">
        {result.all_results.map((r, i) => (
          <ProbabilityBar key={r.label} result={r} rank={i} />
        ))}
      </div>

      {/* Disease detail */}
      <div className="border-t border-slate-100 pt-4">
        <details className="group" open>
          <summary className="flex items-center gap-2 cursor-pointer text-sm font-semibold text-slate-700 mb-3">
            <Info className="w-4 h-4 text-emerald-600" />
            病害详情
            <ChevronDown className="w-4 h-4 ml-auto transition-transform group-open:rotate-180" />
          </summary>

          <div className="space-y-3 text-sm">
            {info.pathogen && info.pathogen !== "无" && (
              <div>
                <p className="text-slate-500 text-xs font-medium mb-1">
                  病原体
                </p>
                <p className="text-slate-700">{info.pathogen}</p>
              </div>
            )}
            <div>
              <p className="text-slate-500 text-xs font-medium mb-1">
                {pred.label.includes("healthy") ? "植株状态" : "典型症状"}
              </p>
              <ul className="space-y-1">
                {(info.symptoms || []).map((s, i) => (
                  <li key={i} className="text-slate-600 flex items-start gap-1.5">
                    <span className="mt-1.5 w-1.5 h-1.5 rounded-full bg-slate-300 flex-shrink-0" />
                    {s}
                  </li>
                ))}
              </ul>
            </div>
            <div>
              <p className="text-slate-500 text-xs font-medium mb-1">
                {pred.label.includes("healthy") ? "养护建议" : "防治措施"}
              </p>
              <ul className="space-y-1">
                {(info.prevention || []).map((p, i) => (
                  <li key={i} className="text-slate-600 flex items-start gap-1.5">
                    <span className="mt-1.5 w-1.5 h-1.5 rounded-full bg-emerald-400 flex-shrink-0" />
                    {p}
                  </li>
                ))}
              </ul>
            </div>
            {info.severity && (
              <div className="flex items-center gap-2 pt-1">
                <span className="text-slate-500 text-xs font-medium">
                  危害等级:
                </span>
                <span
                  className="text-xs font-bold px-2 py-0.5 rounded-full"
                  style={{
                    color: info.color,
                    backgroundColor: `${info.color}15`,
                  }}
                >
                  {info.severity}
                </span>
              </div>
            )}
          </div>
        </details>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════════
// CHAT PANEL
// ═══════════════════════════════════════════════════════════════════════════════

function ChatPanel({ detectionResult }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const chatEndRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    if (detectionResult) {
      const info = DISEASE_DB[detectionResult.prediction.label] || {};
      setMessages([
        {
          role: "assistant",
          content: `检测完成！该叶片被识别为 **${info.name_zh || detectionResult.prediction.display_label}**，置信度 ${detectionResult.prediction.probability.toFixed(1)}%。\n\n您可以继续向我提问关于该病害的详细信息、防治方案或其他农业问题。`,
        },
      ]);
    }
  }, [detectionResult]);

  const buildDetectionContext = () => {
    if (!detectionResult) return "";
    const pred = detectionResult.prediction;
    const info = DISEASE_DB[pred.label] || {};
    return `预测类别: ${info.name_zh || pred.display_label}，置信度: ${pred.probability.toFixed(1)}%，严重程度: ${info.severity || "未知"}`;
  };

  const sendMessage = async (text) => {
    if (!text.trim() || loading) return;
    const userMsg = { role: "user", content: text };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);

    try {
      const history = messages
        .reduce((acc, msg, idx, arr) => {
          if (msg.role === "user" && arr[idx + 1]?.role === "assistant") {
            acc.push({
              user: msg.content,
              assistant: arr[idx + 1].content,
            });
          }
          return acc;
        }, []);

      const formData = new FormData();
      formData.append("message", text);
      formData.append("detection_result", buildDetectionContext());
      formData.append("history", JSON.stringify(history));
      formData.append("use_image", detectionResult ? "true" : "false");

      const res = await axios.post(`${API_BASE}/api/chat`, formData);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: res.data.reply },
      ]);
    } catch (err) {
      const info = DISEASE_DB[detectionResult?.prediction?.label] || {};
      let fallback =
        "抱歉，模型暂时无法响应。";
      if (detectionResult && info.name_zh) {
        fallback = `[离线回复] 当前检测结果为 ${info.name_zh}。\n\n`;
        if (text.includes("防治") || text.includes("药剂") || text.includes("方案")) {
          fallback += "**防治建议：**\n" + info.prevention.map((p, i) => `${i + 1}. ${p}`).join("\n");
        } else if (text.includes("症状") || text.includes("表现")) {
          fallback += "**典型症状：**\n" + info.symptoms.map((s, i) => `${i + 1}. ${s}`).join("\n");
        } else if (text.includes("原因") || text.includes("病原")) {
          fallback += `**病原体：** ${info.pathogen}\n\n该病害在适宜条件下容易发生和流行，需要综合防治。`;
        } else {
          fallback += `**病害信息：**\n- 病原体: ${info.pathogen}\n- 危害等级: ${info.severity}\n\n如需了解更多，请尝试询问"防治方案"或"症状表现"。`;
        }
      }
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: fallback },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const renderMarkdown = (text) => {
    return text
      .split("\n")
      .map((line, i) => {
        line = line.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
        return (
          <p
            key={i}
            className={line.trim() === "" ? "h-2" : ""}
            dangerouslySetInnerHTML={{ __html: line || "&nbsp;" }}
          />
        );
      });
  };

  return (
    <div className="glass-card p-6">
      <div className="flex items-center gap-2 mb-4">
        <MessageCircle className="w-5 h-5 text-emerald-600" />
        <h2 className="text-lg font-bold text-slate-800">智能问答</h2>
        <span className="text-xs text-slate-400 ml-1">
          基于检测结果与模型对话
        </span>
        {messages.length > 1 && (
          <button
            className="ml-auto p-1.5 hover:bg-slate-100 rounded-lg transition-colors"
            onClick={() => setMessages(messages.length > 0 ? [messages[0]] : [])}
            title="清空对话"
          >
            <RefreshCw className="w-4 h-4 text-slate-400" />
          </button>
        )}
      </div>

      {/* Quick questions */}
      {detectionResult && messages.length <= 1 && (
        <div className="mb-4">
          <p className="text-xs text-slate-400 mb-2">快捷提问:</p>
          <div className="flex flex-wrap gap-2">
            {QUICK_QUESTIONS.map((q) => (
              <button
                key={q}
                className="btn-secondary text-xs !py-1.5 !px-3"
                onClick={() => sendMessage(q)}
                disabled={loading}
              >
                {q}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Messages */}
      <div className="h-[360px] overflow-y-auto pr-1 space-y-3">
        {messages.length === 0 && !detectionResult && (
          <div className="flex flex-col items-center justify-center h-full text-center">
            <Sparkles className="w-10 h-10 text-slate-200 mb-3" />
            <p className="text-slate-400 text-sm">
              请先上传图片并完成检测
              <br />
              检测后可在此向模型提问
            </p>
          </div>
        )}

        {messages.map((msg, idx) => (
          <div
            key={idx}
            className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"} animate-fade-in-up`}
          >
            <div
              className={`
                max-w-[85%] px-4 py-3 rounded-2xl text-sm leading-relaxed
                ${msg.role === "user"
                  ? "bg-emerald-600 text-white rounded-br-md"
                  : "bg-slate-100 text-slate-700 rounded-bl-md"
                }
              `}
            >
              {msg.role === "assistant" ? renderMarkdown(msg.content) : msg.content}
            </div>
          </div>
        ))}

        {loading && (
          <div className="flex justify-start animate-fade-in-up">
            <div className="bg-slate-100 text-slate-500 px-4 py-3 rounded-2xl rounded-bl-md text-sm">
              <span className="typing-cursor">思考中</span>
            </div>
          </div>
        )}
        <div ref={chatEndRef} />
      </div>

      {/* Input */}
      <div className="mt-4 flex gap-2">
        <input
          ref={inputRef}
          type="text"
          className="flex-1 px-4 py-2.5 bg-slate-50 border border-slate-200 rounded-xl
            text-sm focus:outline-none focus:ring-2 focus:ring-emerald-500/30
            focus:border-emerald-400 transition-all placeholder:text-slate-400"
          placeholder={
            detectionResult
              ? "输入您关于该病害的问题..."
              : "请先完成图像检测..."
          }
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              sendMessage(input);
            }
          }}
          disabled={!detectionResult || loading}
        />
        <button
          className="btn-primary !px-4"
          onClick={() => sendMessage(input)}
          disabled={!input.trim() || loading || !detectionResult}
        >
          <Send className="w-5 h-5" />
        </button>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════════
// RESEARCH INFO
// ═══════════════════════════════════════════════════════════════════════════════

function ResearchInfoSection() {
  const [open, setOpen] = useState(false);

  return (
    <div className="glass-card overflow-hidden">
      <button
        className="w-full p-5 flex items-center gap-3 hover:bg-slate-50/50 transition-colors"
        onClick={() => setOpen(!open)}
      >
        <FlaskConical className="w-5 h-5 text-emerald-600" />
        <span className="font-bold text-slate-800">研究方法与实验设置</span>
        <span className="text-xs text-slate-400 ml-1">
          基于指令微调视觉语言模型的马铃薯病害识别研究
        </span>
        <ChevronDown
          className={`w-5 h-5 text-slate-400 ml-auto transition-transform duration-300 ${open ? "rotate-180" : ""}`}
        />
      </button>

      {open && (
        <div className="px-5 pb-5 animate-fade-in-up">
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
            {Object.values(RESEARCH_INFO).map((section) => {
              const Icon = section.icon;
              return (
                <div
                  key={section.title}
                  className="bg-slate-50/80 rounded-xl p-4 border border-slate-100"
                >
                  <div className="flex items-center gap-2 mb-3">
                    <Icon className="w-4 h-4 text-emerald-600" />
                    <h3 className="font-semibold text-sm text-slate-800">
                      {section.title}
                    </h3>
                  </div>
                  <div className="space-y-1.5">
                    {section.items.map((item) => (
                      <div key={item.label} className="flex justify-between text-xs">
                        <span className="text-slate-500">{item.label}</span>
                        <span className="font-medium text-slate-700">
                          {item.value}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Method diagram */}
          <div className="mt-4 p-4 bg-emerald-50/50 rounded-xl border border-emerald-100">
            <p className="text-xs font-semibold text-emerald-700 mb-2">
              分类流程
            </p>
            <div className="flex items-center gap-2 flex-wrap text-xs">
              {[
                { icon: ImageIcon, text: "叶片图像" },
                null,
                { icon: Brain, text: "Qwen2.5-VL + LoRA" },
                null,
                { icon: Sparkles, text: "候选标签概率评分" },
                null,
                { icon: Bug, text: "病害分类结果" },
              ].map((item, i) =>
                item === null ? (
                  <span key={i} className="text-emerald-400">
                    →
                  </span>
                ) : (
                  <div
                    key={i}
                    className="flex items-center gap-1 bg-white px-2.5 py-1.5 rounded-lg border border-emerald-100"
                  >
                    <item.icon className="w-3.5 h-3.5 text-emerald-600" />
                    <span className="text-slate-600">{item.text}</span>
                  </div>
                )
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════════
// MAIN APP
// ═══════════════════════════════════════════════════════════════════════════════

export default function App() {
  const [imageFile, setImageFile] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [detecting, setDetecting] = useState(false);
  const [detectionResult, setDetectionResult] = useState(null);

  const handleFileSelect = useCallback((file) => {
    if (!file) {
      setImageFile(null);
      setImagePreview(null);
      setDetectionResult(null);
      return;
    }
    setImageFile(file);
    setDetectionResult(null);
    const reader = new FileReader();
    reader.onload = (e) => setImagePreview(e.target.result);
    reader.readAsDataURL(file);
  }, []);

  const handleDetect = async () => {
    if (!imageFile || detecting) return;
    setDetecting(true);
    setDetectionResult(null);

    try {
      const formData = new FormData();
      formData.append("file", imageFile);
      const res = await axios.post(`${API_BASE}/api/detect`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setDetectionResult(res.data);
    } catch (err) {
      console.error("Detection failed:", err);
      alert("检测失败，请确认后端服务是否运行。");
    } finally {
      setDetecting(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-b from-slate-50 to-slate-100">
      <Header />

      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-6 space-y-6">
        {/* Detection Area */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <ImageUpload
            imagePreview={imagePreview}
            onFileSelect={handleFileSelect}
            onDetect={handleDetect}
            detecting={detecting}
          />
          <DetectionResult result={detectionResult} />
        </div>

        {/* Chat */}
        <ChatPanel detectionResult={detectionResult} />

        {/* Research Info */}
        <ResearchInfoSection />

        {/* Footer */}
        <footer className="text-center text-xs text-slate-400 py-4">
          基于指令微调视觉语言模型的马铃薯病害识别研究 · Qwen2.5-VL-3B-Instruct
          + LoRA · PlantVillage Dataset
        </footer>
      </main>
    </div>
  );
}
