# -*- coding: utf-8 -*-
"""AI Visual Skill -- LangChain Agent 视觉技能模块"""

from __future__ import annotations

import base64, json, logging, math, os, re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Agent integration
try:
    from langchain.agents import create_agent          # langchain >= 1.0 新版 Agent API
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import HumanMessage
    from langchain_core.tools import BaseTool, StructuredTool
    LANGCHAIN_AVAILABLE = True
except ImportError:
    BaseChatModel = None  # type: ignore
    HumanMessage = None  # type: ignore
    BaseTool = None  # type: ignore
    StructuredTool = None  # type: ignore
    create_agent = None  # type: ignore
    LANGCHAIN_AVAILABLE = False

# Pillow -- 图像处理 (必需)
try:
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
    PILLOW_AVAILABLE = True
except ImportError:
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore
    ImageEnhance = None  # type: ignore
    ImageFilter = None  # type: ignore
    ImageFont = None  # type: ignore

# ============================================================================
# 日志
# ============================================================================

logger = logging.getLogger("visual_skill")
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_h)

# ============================================================================
# 数据结构
# ============================================================================


class VisualIntent(str, Enum):
    """视觉意图类型"""
    CREATE_DIAGRAM = "create_diagram"
    EDIT_IMAGE = "edit_image"
    ANALYZE_IMAGE = "analyze_image"
    COMPARE_IMAGES = "compare_images"
    EXTRACT_INFO = "extract_info"
    GENERATE_LAYOUT = "generate_layout"
    UNCLEAR = "unclear"


class DiagramType(str, Enum):
    """图表类型"""
    FLOWCHART = "flowchart"
    ARCHITECTURE = "architecture"
    SEQUENCE = "sequence"
    ER_DIAGRAM = "er_diagram"
    MIND_MAP = "mind_map"
    GANTT = "gantt"
    PIE = "pie"
    BAR = "bar"
    LINE = "line"
    SCATTER = "scatter"
    UML_CLASS = "uml_class"
    NETWORK = "network"
    CUSTOM = "custom"


@dataclass
class VisualSpec:
    """解析后的视觉需求规格"""
    intent: VisualIntent = VisualIntent.UNCLEAR
    diagram_type: Optional[DiagramType] = None
    title: str = ""
    description: str = ""
    elements: List[Dict[str, Any]] = field(default_factory=list)
    relationships: List[Dict[str, str]] = field(default_factory=list)
    style_notes: str = ""
    target_size: Tuple[int, int] = (1200, 800)
    color_palette: List[str] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ImageAnalysis:
    """图片分析结果"""
    path: str = ""
    summary: str = ""
    detailed_description: str = ""
    objects: List[Dict[str, Any]] = field(default_factory=list)
    text_content: str = ""
    colors: List[str] = field(default_factory=list)
    composition: str = ""
    suggested_edits: List[str] = field(default_factory=list)
    raw_response: str = ""


@dataclass
class EditInstruction:
    """编辑指令"""
    operation: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EditResult:
    """编辑结果"""
    success: bool
    output_path: str
    error: str = ""

# ============================================================================
# Prompt 模板
# ============================================================================

VISUAL_INTENT_PROMPT = """你是一个视觉需求解析器。分析用户的输入,判断他们的视觉意图。

用户输入:
{user_input}

请以 JSON 格式返回分析结果:
{
    "intent": "create_diagram | edit_image | analyze_image | compare_images | extract_info | generate_layout | unclear",
    "diagram_type": "flowchart | architecture | sequence | er_diagram | mind_map | gantt | pie | bar | line | scatter | uml_class | network | custom | null",
    "title": "为这个视觉任务起一个简短标题",
    "confidence": 0.0,
    "reasoning": "简要说明你的判断理由",
    "missing_info": ["如果意图不明确，列出需要向用户澄清的问题"]
}
"""


DIAGRAM_SPEC_PROMPT = """你是一个专业的技术图表设计师。根据用户的需求,生成详细的图表规格。

用户需求: {user_input}
图表类型: {diagram_type}

请以 JSON 格式返回:
{
    "title": "图表标题",
    "elements": [
        {"id": "唯一ID", "type": "node", "label": "显示文本", "shape": "rectangle", "x": 0.5, "y": 0.5, "width": 120, "height": 60, "style": {"fill": "#4A90D9", "stroke": "#333", "fontSize": 14}}
    ],
    "relationships": [
        {"from": "源节点ID", "to": "目标节点ID", "label": "关系标签", "type": "solid"}
    ],
    "layout_hint": "从上到下 | 从左到右 | 中心辐射 | 自由布局",
    "style_notes": "配色、字体、间距等风格建议",
    "color_palette": ["#主色", "#辅色", "#强调色", "#背景色"]
}
"""

IMAGE_ANALYSIS_PROMPT = """你是一个专业的视觉分析师。请详细分析以下图片。

{context}

请以 JSON 格式返回:
{
    "summary": "一句话概括图片内容",
    "detailed_description": "详细的画面描述（200字以内）",
    "objects": [{"name": "物体名称", "position": "位置描述", "prominence": "high/medium/low"}],
    "text_content": "图片中的文字内容（如有）",
    "colors": ["主色调1", "主色调2"],
    "composition": "构图分析（对称/三分法/引导线等）",
    "quality_notes": "图片质量评价",
    "suggested_edits": ["编辑建议1", "编辑建议2"]
}
"""

EDIT_PLANNING_PROMPT = """你是一个图片编辑专家。根据用户的编辑需求和当前图片分析,规划编辑步骤。

图片尺寸: {image_width} x {image_height} 像素

用户需求: {user_request}
当前图片分析: {analysis_summary}
{completed_steps_section}
请以 JSON 数组返回**剩余**编辑步骤 (几何操作 crop/resize/rotate 之后会触发重新规划, 因此后续步骤的坐标请基于当前给出的图片尺寸):

[
    {{
        "operation": "crop | resize | rotate | draw_text | draw_shape | overlay | filter | adjust_color",
        "params": {{}},
        "reason": "为什么需要这一步"
    }}
]

常用操作及参数:
- crop: {{"left": 0, "top": 0, "right": 100, "bottom": 100}}
- resize: {{"width": 800, "height": 600, "keep_aspect": true}}
- rotate: {{"angle": 90}}
- draw_text: {{"text": "...", "x": 50, "y": 50, "font_size": 24, "color": "#000000"}}
- draw_shape: {{"shape": "rectangle/circle/arrow", "x": 0, "y": 0, "width": 100, "height": 100, "color": "#000", "fill": "#fff"}}
- overlay: {{"image_path": "path", "x": 0, "y": 0, "alpha": 0.8}}
- filter: {{"type": "blur/sharpen/grayscale/brightness/contrast", "amount": 1.5}}
- adjust_color: {{"brightness": 1.0, "contrast": 1.0, "saturation": 1.0}}
"""

GEOMETRIC_OPERATIONS = {"crop", "resize", "rotate"}
"""会改变画布尺寸/坐标系,触发后续步骤重新规划的操作集合"""

EDIT_REPLAN_PROMPT = """之前的编辑计划因几何操作改变了画布,需要基于新尺寸重新规划剩余步骤。

新的图片尺寸: {image_width} x {image_height} 像素
原始用户需求: {user_request}
已完成的编辑步骤: {completed_steps}

请基于**新的图片尺寸**规划剩余编辑步骤, 返回 JSON 数组 (若无剩余步骤, 返回 []):
"""

def _plan_edit_steps(model, image_width: int, image_height: int, user_request: str, analysis_summary: str, completed_steps: List[str] = None) -> List[EditInstruction]:
    """调用 LLM 规划编辑步骤, 返回 EditInstruction 列表"""
    if completed_steps:
        completed_str = "\n".join(f"  - {s}" for s in completed_steps) if completed_steps else "  (无)"
        completed_section = f"\n已完成的编辑步骤:\n{completed_str}\n"
        prompt = EDIT_REPLAN_PROMPT.format(
            image_width=image_width, image_height=image_height,
            user_request=user_request, completed_steps=completed_str,
        )
    else:
        completed_section = ""
        prompt = EDIT_PLANNING_PROMPT.format(
            image_width=image_width, image_height=image_height,
            user_request=user_request, analysis_summary=analysis_summary,
            completed_steps_section=completed_section,
        )

    msg = model.invoke(prompt)
    raw = _extract_text_from_msg(msg)
    steps_data = _safe_json_parse(raw)

    if isinstance(steps_data, dict):
        steps_data = [steps_data]

    instructions = []
    for s in steps_data:
        if not isinstance(s, dict):
            continue
        op = s.get("operation", "")
        if not op:
            continue
        instructions.append(EditInstruction(operation=op, params=s.get("params", {})))
    return instructions

# ============================================================================
# 基础工具函数
# ============================================================================

def _encode_image_to_base64(image_path: str):
    """将图片编码为 base64 data URI (用于发送给视觉模型)

    超过 VISUAL_SKILL_MAX_IMAGE_MB (默认 10MB) 或 VISUAL_SKILL_MAX_IMAGE_DIM
    (默认 2048px 任一边) 的图片会先在内存中等比压缩, 降低 token 消耗。
    """
    path = Path(image_path)
    if not path.exists():
        logger.error(f"图片不存在: {image_path}")
        return None
    try:
        ext = path.suffix.lower()
        mime_map = {
            ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
        }
        target_mime = mime_map.get(ext, "image/png")
        max_mb = float(os.environ.get("VISUAL_SKILL_MAX_IMAGE_MB", "10"))
        max_dim = int(os.environ.get("VISUAL_SKILL_MAX_IMAGE_DIM", "2048"))

        raw = path.read_bytes()
        file_mb = len(raw) / (1024 * 1024)

        # 小文件且扩展名为 JPEG/PNG/WebP 时, 仍需检查像素尺寸是否超限
        if file_mb <= max_mb and ext in (".jpg", ".jpeg", ".png", ".webp"):
            # 快速检查像素尺寸 (不解码, 只读 header)
            try:
                with Image.open(path) as _check:
                    check_w, check_h = _check.size
                if max(check_w, check_h) <= max_dim:
                    b64 = base64.b64encode(raw).decode("utf-8")
                    return f"data:{target_mime};base64,{b64}"
            except Exception:
                # header 读取失败, 退回到完整解码压缩路径
                pass

        # 大图或需检查尺寸: 解码后按 max_dim 等比压缩
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
            img = img.convert("RGB").resize(new_size, Image.LANCZOS)
        else:
            img = img.convert("RGB")

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        logger.info(f"图片已压缩: {file_mb:.1f}MB -> {len(buf.getvalue())/(1024*1024):.1f}MB")
        return f"data:image/jpeg;base64,{b64}"
    except Exception as e:
        logger.error(f"图片编码失败 {image_path}: {e}")
        return None


def _safe_json_parse(raw: str):
    """尽可能安全地从 LLM 输出中提取 JSON"""
    raw = str(raw) if not isinstance(raw, str) else raw
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        pass
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw)
    if m:
        try:
            return json.loads(m.group(1))
        except (json.JSONDecodeError, TypeError):
            pass
    # 尝试匹配 JSON 对象 {...}
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            return json.loads(m.group(0))
        except (json.JSONDecodeError, TypeError):
            pass
    # 尝试匹配 JSON 数组 [...] (如 edit_image_tool 的规划步骤)
    m = re.search(r"\[[\s\S]*\]", raw)
    if m:
        try:
            return json.loads(m.group(0))
        except (json.JSONDecodeError, TypeError):
            pass
    logger.warning(f"无法解析 JSON: {raw[:300]}...")
    return {}


def _extract_text_from_msg(msg: "Any") -> str:
    """从 LangChain 消息对象中安全提取纯文本内容"""
    if msg is None:
        return ""
    if isinstance(msg, str):
        return msg
    raw = getattr(msg, "content", None)
    if raw is None:
        return str(msg)
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts = []
        for block in raw:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts) if parts else str(raw)
    return str(raw)


def _safe_int(value: Any, default: int) -> int:
    """安全转 int,None 或非法值回退到默认值"""
    try:
        if value is None:
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float) -> float:
    """安全转 float,None 或非法值回退到默认值"""
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _sanitize_mermaid_id(node_id: str) -> str:
    """清洗 Mermaid 节点 ID: 非法字符替换为下划线,数字开头加前缀"""
    safe = re.sub(r"[^0-9A-Za-z_]", "_", str(node_id))
    if not safe:
        safe = "node"
    if safe[0].isdigit():
        safe = "n_" + safe
    return safe


def _save_image(img: "Image.Image", output_path: str) -> str:
    """按扩展名保存图片 (默认 PNG); JPEG/BMP 不支持透明通道,自动合成到白底"""
    ext = Path(output_path).suffix.lower()
    format_map = {
        ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG",
        ".webp": "WEBP", ".bmp": "BMP", ".gif": "GIF",
    }
    save_format = format_map.get(ext, "PNG")
    out = img
    if save_format in ("JPEG", "BMP") and img.mode == "RGBA":
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])
        out = background
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.save(output_path, save_format)
    return output_path


# ============================================================================
# 核心类: ImageAnalyzer — 图片分析器
# ============================================================================

class ImageAnalyzer:
    """
    图片分析器 — 支持视觉理解模型 (VLM)

    功能:
      - 单图深度分析
      - 图片文字提取 (OCR)
      - 多图对比
      - 结果缓存
    """

    def __init__(self, model: BaseChatModel):
        self.model = model
        self._analysis_cache: Dict[Any, ImageAnalysis] = {}

    def analyze(
        self,
        image_path: str,
        focus: Optional[str] = None,
        use_cache: bool = True,
    ) -> ImageAnalysis:
        """分析一张图片,返回 ImageAnalysis 结果"""
        path = str(Path(image_path).resolve())
        try:
            file_mtime = os.path.getmtime(path)
        except OSError:
            file_mtime = 0
        cache_key = (path, focus or "", file_mtime)

        if use_cache and cache_key in self._analysis_cache:
            logger.info(f"使用缓存的分析结果: {path} (focus={focus})")
            return self._analysis_cache[cache_key]

        b64 = _encode_image_to_base64(path)
        if b64 is None:
            return ImageAnalysis(path=path, summary="[无法读取图片]")

        context = f"分析重点: {focus}" if focus else ""
        prompt = IMAGE_ANALYSIS_PROMPT.format(context=context)

        try:
            msg = self.model.invoke([
                HumanMessage(content=[
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": b64}},
                ])
            ])
            raw = _extract_text_from_msg(msg)
        except Exception as e:
            logger.error(f"模型调用失败: {e}")
            return ImageAnalysis(path=path, summary=f"[分析失败: {e}]")

        data = _safe_json_parse(raw)
        result = ImageAnalysis(
            path=path,
            summary=data.get("summary", ""),
            detailed_description=data.get("detailed_description", ""),
            objects=data.get("objects", []),
            text_content=data.get("text_content", ""),
            colors=data.get("colors", []),
            composition=data.get("composition", ""),
            suggested_edits=data.get("suggested_edits", []),
            raw_response=str(raw),
        )

        if use_cache:
            self._analysis_cache[cache_key] = result
        return result

    def compare(self, paths: List[str], question: str = "请比较这些图片的异同") -> str:
        """对比多张图片"""
        max_images = int(os.environ.get("VISUAL_SKILL_MAX_COMPARE_IMAGES", "10"))
        if len(paths) > max_images:
            logger.warning(f"图片数量 {len(paths)} 超过上限 {max_images}, 仅取前 {max_images} 张")
            paths = paths[:max_images]
        contents: List[Dict[str, Any]] = [{"type": "text", "text": question}]
        skipped: List[str] = []
        for p in paths:
            b64 = _encode_image_to_base64(p)
            if b64:
                contents.append({"type": "image_url", "image_url": {"url": b64}})
            else:
                skipped.append(str(p))

        if not any(isinstance(b, dict) and b.get("type") == "image_url" for b in contents):
            return "[ERR] 没有可读取的图片可供对比"

        try:
            msg = self.model.invoke([HumanMessage(content=contents)])
            raw = _extract_text_from_msg(msg)
        except Exception as e:
            logger.error(f"图片对比失败: {e}")
            return f"[ERR] 图片对比失败: {e}"

        if skipped:
            raw = f"[WARN] 跳过无法读取的图片: {skipped}\n\n" + raw
        return raw

    def extract_text(self, image_path: str) -> str:
        """从图片中提取文字 (OCR)"""
        analysis = self.analyze(image_path, focus="请仅提取图片中的所有文字内容,逐行列出。")
        return analysis.text_content

    def clear_cache(self):
        """清空分析结果缓存"""
        self._analysis_cache.clear()

# ============================================================================
# 核心类: VisualRequirementParser — 需求解析器
# ============================================================================

class VisualRequirementParser:
    """将自然语言需求解析为结构化的 VisualSpec"""

    def __init__(self, model: BaseChatModel):
        self.model = model

    def parse_intent(self, user_input: str) -> Dict[str, Any]:
        """解析用户的视觉意图"""
        prompt = VISUAL_INTENT_PROMPT.format(user_input=user_input)
        msg = self.model.invoke(prompt)
        raw = _extract_text_from_msg(msg)
        result = _safe_json_parse(raw)
        if isinstance(result, list):
            result = result[0] if result else {}
        return result

    def parse_diagram_spec(self, user_input: str, diagram_type: str) -> VisualSpec:
        """将用户的图表需求转为详细的 VisualSpec"""
        prompt = DIAGRAM_SPEC_PROMPT.format(user_input=user_input, diagram_type=diagram_type)
        msg = self.model.invoke(prompt)
        raw = _extract_text_from_msg(msg)
        data = _safe_json_parse(raw)
        if isinstance(data, list):
            data = data[0] if data else {}

        dt = None
        valid_types = [d.value for d in DiagramType]
        if diagram_type in valid_types:
            dt = DiagramType(diagram_type)
        else:
            dt = DiagramType.CUSTOM

        return VisualSpec(
            intent=VisualIntent.CREATE_DIAGRAM,
            diagram_type=dt,
            title=data.get("title", ""),
            description=user_input,
            elements=data.get("elements", []),
            relationships=data.get("relationships", []),
            style_notes=data.get("style_notes", ""),
            color_palette=data.get("color_palette", ["#4A90D9", "#50C878", "#FF6B6B", "#F5F5F5"]),
        )

    def parse_full(self, user_input: str) -> VisualSpec:
        """完整解析: 先识别意图,再根据意图深入解析"""
        intent_data = self.parse_intent(user_input)
        intent_str = intent_data.get("intent", "unclear")
        diagram_type = intent_data.get("diagram_type")

        if intent_str == "create_diagram" and diagram_type:
            spec = self.parse_diagram_spec(user_input, diagram_type)
            spec.intent = VisualIntent.CREATE_DIAGRAM
        else:
            try:
                valid_values = [v.value for v in VisualIntent]
                intent = VisualIntent(intent_str) if intent_str in valid_values else VisualIntent.UNCLEAR
            except ValueError:
                intent = VisualIntent.UNCLEAR
            spec = VisualSpec(intent=intent, description=user_input)

        spec.title = intent_data.get("title", spec.title)
        return spec

# ============================================================================
# 核心类: DiagramRenderer — 图表渲染器
# ============================================================================

class DiagramRenderer:
    """图表渲染器 — 将 VisualSpec 渲染为 PNG 图片,同时支持 Mermaid 导出"""

    DEFAULT_BG = "#FFFFFF"
    DEFAULT_FONT_SIZE = 16
    TITLE_FONT_SIZE = 28

    PALETTES = {
        "ocean": ["#0077B6", "#00B4D8", "#90E0EF", "#CAF0F8", "#03045E"],
        "forest": ["#2D6A4F", "#40916C", "#52B788", "#95D5B2", "#1B4332"],
        "sunset": ["#FF6B6B", "#FF8E72", "#FFA07A", "#FFD166", "#FF2442"],
        "corporate": ["#4A90D9", "#50C878", "#F5A623", "#D0021B", "#9B9B9B"],
        "mono": ["#333333", "#666666", "#999999", "#CCCCCC", "#F0F0F0"],
    }

    def __init__(self):
        self._font_path: str = ""
        if Image is None:
            raise ImportError("需要安装 Pillow: pip install pillow")
        self._scan_fonts()

    def _scan_fonts(self):
        """扫描常见字体目录,找到第一个可用的中文字体"""
        common_font_dirs = [
            "C:/Windows/Fonts",
            "/usr/share/fonts",
            "/System/Library/Fonts",
        ]
        chinese_fonts = [
            "msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc",
            "NotoSansCJK-Regular.ttc", "SourceHanSansSC-Regular.otf",
            "PingFang Regular.ttf", "STHeiti Light.ttc",
        ]
        for d in common_font_dirs:
            dp = Path(d)
            if not dp.exists():
                continue
            for f in chinese_fonts:
                fp = dp / f
                if fp.exists():
                    self._font_path = str(fp)
                    return
        logger.warning("未找到中文字体,中文文本可能显示为方框")

    def _get_font(self, size: int) -> ImageFont.FreeTypeFont:
        """获取指定字号的字体,失败时回退到默认字体"""
        if self._font_path:
            try:
                return ImageFont.truetype(self._font_path, size)
            except Exception:
                pass
        return ImageFont.load_default()

    @staticmethod
    def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
        """将十六进制颜色转为 RGB 元组"""
        hex_color = hex_color.lstrip("#")
        if len(hex_color) == 3:
            hex_color = "".join(c * 2 for c in hex_color)
        return (
            int(hex_color[0:2], 16),
            int(hex_color[2:4], 16),
            int(hex_color[4:6], 16),
        )

    def _draw_node(
        self,
        draw: ImageDraw.Draw,
        element: Dict[str, Any],
        canvas_w: int,
        canvas_h: int,
        palette: List[str],
    ):
        """在画布上绘制单个节点"""
        shape = element.get("shape", "rectangle")
        label = element.get("label", "")
        rx = _safe_float(element.get("x"), 0.5)
        ry = _safe_float(element.get("y"), 0.5)
        w = _safe_int(element.get("width"), 120)
        h = _safe_int(element.get("height"), 60)
        style = element.get("style", {})

        cx = int(rx * canvas_w)
        cy = int(ry * canvas_h)
        x1, y1 = cx - w // 2, cy - h // 2
        x2, y2 = cx + w // 2, cy + h // 2

        fill_hex = style.get("fill", palette[0] if palette else "#4A90D9")
        stroke_hex = style.get("stroke", palette[-1] if len(palette) > 1 else "#333333")
        fill = self._hex_to_rgb(fill_hex)
        stroke = self._hex_to_rgb(stroke_hex)
        font_size = _safe_int(style.get("fontSize"), self.DEFAULT_FONT_SIZE)
        font = self._get_font(font_size)

        if shape == "rectangle":
            draw.rounded_rectangle([x1, y1, x2, y2], radius=8, fill=fill, outline=stroke, width=2)
        elif shape == "ellipse":
            draw.ellipse([x1, y1, x2, y2], fill=fill, outline=stroke, width=2)
        elif shape == "diamond":
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2
            pts = [(mx, y1), (x2, my), (mx, y2), (x1, my)]
            draw.polygon(pts, fill=fill, outline=stroke, width=2)
        elif shape == "parallelogram":
            offset = w // 6
            pts = [(x1 + offset, y1), (x2, y1), (x2 - offset, y2), (x1, y2)]
            draw.polygon(pts, fill=fill, outline=stroke, width=2)
        elif shape == "cylinder":
            draw.rounded_rectangle([x1, y1 + 10, x2, y2 - 10], radius=0, fill=fill, outline=stroke, width=2)
            draw.ellipse([x1, y1, x2, y1 + 20], fill=fill, outline=stroke, width=2)
            draw.ellipse([x1, y2 - 20, x2, y2], fill=fill, outline=stroke, width=2)
        elif shape == "cloud":
            for ox, oy, ow, oh in [
                (-w // 8, 0, w // 2, h),
                (w // 8, -h // 6, w // 2, h),
                (w // 8, h // 6, w // 2, h),
                (w // 4, 0, w // 2, h),
            ]:
                draw.ellipse(
                    [cx + ox - ow // 2, cy + oy - oh // 2, cx + ox + ow // 2, cy + oy + oh // 2],
                    fill=fill, outline=stroke, width=2,
                )
            draw.rounded_rectangle([x1, y1, x2, y2], radius=20, fill=fill, outline=None)
        else:
            draw.rounded_rectangle([x1, y1, x2, y2], radius=8, fill=fill, outline=stroke, width=2)

        # 标签文字
        if label:
            text_color = style.get("textColor", "#FFFFFF")
            try:
                bbox = draw.textbbox((0, 0), label, font=font)
            except Exception:
                bbox = (0, 0, len(label) * font_size // 2, font_size)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx, ty = cx - tw // 2, cy - th // 2
            draw.text((tx, ty), label, fill=text_color, font=font)

    def _intersect_shape_boundary(self, cx, cy, tx, ty, shape, w, h):
        """计算从节点中心 (cx,cy) 到目标点 (tx,ty) 的射线与节点边界的交点"""
        dx = tx - cx
        dy = ty - cy
        length = math.hypot(dx, dy)
        if length == 0:
            return cx, cy

        if shape == "ellipse":
            a, b = w / 2, h / 2
            k = dx / (a * length) if a > 0 else 0
            l = dy / (b * length) if b > 0 else 0
            denom = math.sqrt(k * k + l * l)
            t = 1.0 / denom if denom > 0 else 0
            return cx + dx * t / length, cy + dy * t / length

        elif shape == "diamond":
            mx, my = cx, cy
            half_w, half_h = w / 2, h / 2
            edges = [
                ((mx, my - half_h), (mx + half_w, my)),
                ((mx + half_w, my), (mx, my + half_h)),
                ((mx, my + half_h), (mx - half_w, my)),
                ((mx - half_w, my), (mx, my - half_h)),
            ]
            best_t = float("inf")
            best_pt = (tx, ty)
            for (ex1, ey1), (ex2, ey2) in edges:
                pt = self._line_intersect(cx, cy, tx, ty, ex1, ey1, ex2, ey2)
                if pt:
                    t = math.hypot(pt[0] - cx, pt[1] - cy)
                    if t < best_t:
                        best_t = t
                        best_pt = pt
            return best_pt if best_t < float("inf") else (tx, ty)

        elif shape == "parallelogram":
            offset = w / 6
            half_w, half_h = w / 2, h / 2
            edges = [
                ((cx - half_w + offset, cy - half_h), (cx + half_w, cy - half_h)),
                ((cx + half_w, cy - half_h), (cx + half_w - offset, cy + half_h)),
                ((cx + half_w - offset, cy + half_h), (cx - half_w, cy + half_h)),
                ((cx - half_w, cy + half_h), (cx - half_w + offset, cy - half_h)),
            ]
            best_t = float("inf")
            best_pt = (tx, ty)
            for (ex1, ey1), (ex2, ey2) in edges:
                pt = self._line_intersect(cx, cy, tx, ty, ex1, ey1, ex2, ey2)
                if pt:
                    t = math.hypot(pt[0] - cx, pt[1] - cy)
                    if t < best_t:
                        best_t = t
                        best_pt = pt
            return best_pt if best_t < float("inf") else (tx, ty)

        else:
            # rectangle / rounded-rectangle / cylinder / cloud
            half_w, half_h = w / 2, h / 2
            left, right = cx - half_w, cx + half_w
            top, bottom = cy - half_h, cy + half_h
            edges = [
                (left, top, right, top),
                (right, top, right, bottom),
                (right, bottom, left, bottom),
                (left, bottom, left, top),
            ]
            best_t = float("inf")
            best_pt = (tx, ty)
            for ex1, ey1, ex2, ey2 in edges:
                pt = self._line_intersect(cx, cy, tx, ty, ex1, ey1, ex2, ey2)
                if pt:
                    t = math.hypot(pt[0] - cx, pt[1] - cy)
                    if t < best_t:
                        best_t = t
                        best_pt = pt
            return best_pt if best_t < float("inf") else (tx, ty)

    @staticmethod
    def _line_intersect(x1, y1, x2, y2, x3, y3, x4, y4):
        """求线段 (x1,y1)-(x2,y2) 与 (x3,y3)-(x4,y4) 的交点,不存在返回 None"""
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-9:
            return None
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
        if 0 <= t <= 1 and 0 <= u <= 1:
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
        return None

    def _draw_edge(
        self,
        draw: ImageDraw.Draw,
        rel: Dict[str, str],
        elements: List[Dict[str, Any]],
        canvas_w: int,
        canvas_h: int,
    ):
        """在画布上绘制一条连线 (从节点边界到节点边界)"""
        from_id = rel.get("from", "")
        to_id = rel.get("to", "")
        label = rel.get("label", "")
        line_type = rel.get("type", "solid")

        src = next((e for e in elements if e.get("id") == from_id), None)
        dst = next((e for e in elements if e.get("id") == to_id), None)
        if not src or not dst:
            return

        # 源/目标节点中心
        scx = int(_safe_float(src.get("x"), 0.5) * canvas_w)
        scy = int(_safe_float(src.get("y"), 0.5) * canvas_h)
        dcx = int(_safe_float(dst.get("x"), 0.5) * canvas_w)
        dcy = int(_safe_float(dst.get("y"), 0.5) * canvas_h)

        sw = _safe_int(src.get("width"), 120)
        sh = _safe_int(src.get("height"), 60)
        dw = _safe_int(dst.get("width"), 120)
        dh = _safe_int(dst.get("height"), 60)
        sshape = src.get("shape", "rectangle")
        dshape = dst.get("shape", "rectangle")

        # 从源节点边界出发
        sx, sy = self._intersect_shape_boundary(scx, scy, dcx, dcy, sshape, sw, sh)
        # 到达目标节点边界
        ex, ey = self._intersect_shape_boundary(dcx, dcy, scx, scy, dshape, dw, dh)

        color = "#999999"
        if line_type == "dashed":
            self._draw_dashed_line(draw, sx, sy, ex, ey, fill=color, width=2)
        elif line_type == "dotted":
            self._draw_dashed_line(draw, sx, sy, ex, ey, fill=color, width=1, dash_len=3, gap_len=5)
        else:
            draw.line([(sx, sy), (ex, ey)], fill=color, width=2)

        # 箭头头部
        self._draw_arrow_head(draw, sx, sy, ex, ey, color)

        if label:
            mx, my = (sx + ex) // 2, (sy + ey) // 2
            font = self._get_font(12)
            try:
                bbox = draw.textbbox((0, 0), label, font=font)
            except Exception:
                bbox = (0, 0, len(label) * 6, 12)
            draw.text((mx - (bbox[2] - bbox[0]) // 2, my - 14), label, fill="#555555", font=font)

    @staticmethod
    def _draw_dashed_line(draw, x1, y1, x2, y2, fill, width=1, dash_len=8, gap_len=4):
        """绘制虚线"""
        total_len = math.hypot(x2 - x1, y2 - y1)
        if total_len == 0:
            return
        dx = (x2 - x1) / total_len
        dy = (y2 - y1) / total_len
        pos = 0.0
        while pos < total_len:
            s = pos
            e = min(pos + dash_len, total_len)
            draw.line([(x1 + dx * s, y1 + dy * s), (x1 + dx * e, y1 + dy * e)], fill=fill, width=width)
            pos += dash_len + gap_len

    @staticmethod
    def _draw_arrow_head(draw, x1, y1, x2, y2, color, size=10):
        """在 (x2,y2) 处绘制箭头头部"""
        angle = math.atan2(y2 - y1, x2 - x1)
        pts = [
            (x2, y2),
            (x2 - size * math.cos(angle - 0.5), y2 - size * math.sin(angle - 0.5)),
            (x2 - size * math.cos(angle + 0.5), y2 - size * math.sin(angle + 0.5)),
        ]
        draw.polygon(pts, fill=color)

    def render(self, spec: VisualSpec, output_path: Optional[str] = None) -> str:
        """
        将 VisualSpec 渲染为 PNG 图片

        Args:
            spec: 视觉需求规格
            output_path: 输出文件路径 (默认 D:/output_diagram.png)

        Returns:
            生成的图片文件路径
        """
        if output_path is None:
            output_path = "D:/output_diagram.png"

        w, h = spec.target_size
        bg = self.DEFAULT_BG
        palette = spec.color_palette or self.PALETTES["ocean"]

        img = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(img)

        # ── 标题 ──
        title_height = 0
        if spec.title:
            title_font = self._get_font(self.TITLE_FONT_SIZE)
            try:
                tbbox = draw.textbbox((0, 0), spec.title, font=title_font)
            except Exception:
                tbbox = (0, 0, len(spec.title) * 14, self.TITLE_FONT_SIZE)
            title_w = tbbox[2] - tbbox[0]
            title_h = tbbox[3] - tbbox[1]
            title_height = title_h + 40  # 文字高度 + 上下留白
            draw.text(((w - title_w) // 2, 20), spec.title, fill="#1a1a1a", font=title_font)
            # 标题下方分隔线
            draw.line([(40, title_height - 8), (w - 40, title_height - 8)], fill="#E0E0E0", width=1)

        # ── 元素 ──
        title_bottom = title_height + 10  # 标题区底部 (px)
        y_offset = max(60, title_bottom)
        for elem in spec.elements:
            try:
                elem_h = _safe_int(elem.get("height"), 60)
                # y 是中心坐标,节点顶部 = 中心 - 半高
                min_center_y_px = title_bottom + elem_h // 2
                min_center_y_frac = min_center_y_px / h if h > 0 else 0.05

                if "x" not in elem or "y" not in elem:
                    if y_offset < min_center_y_px:
                        y_offset = min_center_y_px
                    elem["x"] = elem.get("x", 0.5)
                    elem["y"] = elem.get("y", y_offset / h)
                    y_offset += elem_h + 20
                else:
                    # 显式坐标: 钳制使节点顶部不进入标题区
                    if _safe_float(elem.get("y"), 0.0) < min_center_y_frac:
                        elem["y"] = min_center_y_frac
                self._draw_node(draw, elem, w, h, palette)
            except Exception as e:
                logger.warning(f"跳过无法绘制的元素 [{elem.get('id', '?')}]: {e}")
                continue

        # ── 连线 ──
        for rel in spec.relationships:
            try:
                self._draw_edge(draw, rel, spec.elements, w, h)
            except Exception as e:
                logger.warning(f"跳过无法绘制的连线 {rel.get('from', '?')} -> {rel.get('to', '?')}: {e}")
                continue

        # ── 风格备注 ──
        if spec.style_notes:
            note_font = self._get_font(11)
            draw.text((10, h - 30), f"[Visual Skill] {spec.style_notes[:100]}", fill="#AAAAAA", font=note_font)

        # ── 保存 ──
        _save_image(img, output_path)
        logger.info(f"图表已保存到: {output_path}")
        return output_path

    def render_to_mermaid(self, spec: VisualSpec) -> str:
        """将 VisualSpec 转为 Mermaid.js 代码 (便于用户二次编辑)"""
        lines = []
        dt = spec.diagram_type

        if dt == DiagramType.FLOWCHART:
            lines.append("graph TD")
            # 先输出全部节点定义 (保留 label 和形状,避免连线节点显示为裸 ID)
            id_map: Dict[str, str] = {}
            for elem in spec.elements:
                eid = str(elem.get("id") or "")
                safe_id = _sanitize_mermaid_id(eid)
                id_map[eid] = safe_id
                label = str(elem.get("label") or "")
                safe_label = (
                    label.replace('"', "'")
                    .replace("[", "(").replace("]", ")")
                    .replace("{", "(").replace("}", ")")
                )
                shape = elem.get("shape", "rectangle")
                shape_map = {
                    "rectangle": f"{safe_id}[{safe_label}]",
                    "ellipse": f"{safe_id}(({safe_label}))",
                    "diamond": f"{safe_id}{{{safe_label}}}",
                    "parallelogram": f"{safe_id}[/{safe_label}/]",
                }
                lines.append(f"    {shape_map.get(shape, f'{safe_id}[{safe_label}]')}")
            # 再输出连线
            for rel in spec.relationships:
                src = id_map.get(rel.get("from", ""), _sanitize_mermaid_id(rel.get("from", "")))
                dst = id_map.get(rel.get("to", ""), _sanitize_mermaid_id(rel.get("to", "")))
                lbl = str(rel.get("label", "")).replace("|", "/")
                arrow = "-.->" if rel.get("type") == "dashed" else "-->"
                if lbl:
                    lines.append(f"    {src}{arrow}|{lbl}|{dst}")
                else:
                    lines.append(f"    {src}{arrow}{dst}")

        elif dt == DiagramType.SEQUENCE:
            lines.append("sequenceDiagram")
            for rel in spec.relationships:
                src = _sanitize_mermaid_id(rel.get("from", ""))
                dst = _sanitize_mermaid_id(rel.get("to", ""))
                lbl = str(rel.get("label", ""))
                lines.append(f"    {src}->>{dst}: {lbl}")

        elif dt == DiagramType.ER_DIAGRAM:
            lines.append("erDiagram")
            for rel in spec.relationships:
                src = _sanitize_mermaid_id(rel.get("from", ""))
                dst = _sanitize_mermaid_id(rel.get("to", ""))
                lbl = str(rel.get("label", "")).replace('"', "'")
                lines.append(f'    {src} ||--o| {dst} : "{lbl}"')

        else:
            lines.append("graph TD")
            lines.append(f"    A[{spec.title or 'Diagram'}]")
            for rel in spec.relationships:
                lines.append(f"    {rel.get('from', '')} --> {rel.get('to', '')}")

        return "\n".join(lines)

# ============================================================================
# 核心类: ImageEditor — 图片编辑器
# ============================================================================

class ImageEditor:
    """图片编辑器: 裁剪/缩放/旋转/标注/滤镜/叠加"""

    def __init__(self):
        if Image is None:
            raise ImportError("需要安装 Pillow: pip install pillow")

    @staticmethod
    def load(path: str) -> Image.Image:
        """加载图片并统一转为 RGBA"""
        with Image.open(path) as img:
            return img.convert("RGBA")

    def execute(
        self,
        image_path: str,
        instructions: List[EditInstruction],
        output_path: str,
    ) -> EditResult:
        """执行一组编辑指令并保存结果

        Args:
            image_path: 原图路径
            instructions: 编辑指令列表
            output_path: 输出路径

        Returns:
            EditResult
        """
        try:
            img = self.load(image_path)
        except Exception as e:
            return EditResult(success=False, output_path=output_path, error=f"无法加载图片: {e}")

        failed_steps: List[str] = []
        succeeded = 0
        for inst in instructions:
            try:
                img = self._apply(img, inst)
                succeeded += 1
            except Exception as e:
                msg = f"[{inst.operation}] {e}"
                logger.warning(f"编辑步骤失败 {msg}")
                failed_steps.append(msg)

        if not instructions:
            return EditResult(success=False, output_path=output_path, error="编辑指令列表为空")

        if succeeded == 0:
            return EditResult(
                success=False,
                output_path=output_path,
                error="所有编辑步骤均失败: " + "; ".join(failed_steps),
            )

        _save_image(img, output_path)
        logger.info(f"编辑结果已保存: {output_path} ({succeeded}/{len(instructions)} 步成功)")
        if failed_steps:
            return EditResult(
                success=False,
                output_path=output_path,
                error="; ".join(failed_steps),
            )
        return EditResult(success=True, output_path=output_path)

    def execute_with_replan(
        self,
        image_path: str,
        model,
        user_request: str,
        analysis_summary: str,
        output_path: str,
        max_replans: int = 3,
    ) -> EditResult:
        """执行编辑, 在几何操作 (crop/resize/rotate) 后基于新尺寸重新规划剩余步骤"""
        try:
            img = self.load(image_path)
        except Exception as e:
            return EditResult(success=False, output_path=output_path, error=f"无法加载图片: {e}")

        failed_steps: List[str] = []
        succeeded = 0
        completed: List[str] = []
        replan_count = 0

        instructions = _plan_edit_steps(
            model, img.width, img.height, user_request, analysis_summary
        )
        if not instructions:
            return EditResult(success=False, output_path=output_path, error="未能解析出有效的编辑步骤")

        while instructions:
            inst = instructions.pop(0)
            try:
                img = self._apply(img, inst)
                succeeded += 1
                step_desc = f"{inst.operation}({inst.params})"
                completed.append(step_desc)

                if inst.operation in GEOMETRIC_OPERATIONS and instructions and replan_count < max_replans:
                    replan_count += 1
                    logger.info(f"几何操作 {inst.operation} 完成, 重新规划剩余步骤 "
                                f"(新尺寸 {img.width}x{img.height}, 第 {replan_count}/{max_replans} 次)")
                    new_steps = _plan_edit_steps(
                        model, img.width, img.height, user_request,
                        analysis_summary, completed_steps=completed,
                    )
                    instructions = new_steps
            except Exception as e:
                msg = f"[{inst.operation}] {e}"
                logger.warning(f"编辑步骤失败 {msg}")
                failed_steps.append(msg)

        if succeeded == 0:
            return EditResult(
                success=False,
                output_path=output_path,
                error="所有编辑步骤均失败: " + "; ".join(failed_steps),
            )

        _save_image(img, output_path)
        logger.info(f"编辑结果已保存: {output_path} ({succeeded} 步成功, {replan_count} 次重规划)")
        if failed_steps:
            return EditResult(
                success=False,
                output_path=output_path,
                error="; ".join(failed_steps),
            )
        return EditResult(success=True, output_path=output_path)

    def _apply(self, img: Image.Image, inst: EditInstruction) -> Image.Image:
        """应用单条编辑指令"""
        p = inst.params

        if inst.operation == "crop":
            return img.crop((
                _safe_int(p.get("left"), 0),
                _safe_int(p.get("top"), 0),
                _safe_int(p.get("right"), img.width),
                _safe_int(p.get("bottom"), img.height),
            ))

        elif inst.operation == "resize":
            w = _safe_int(p.get("width"), img.width)
            h = _safe_int(p.get("height"), img.height)
            keep = p.get("keep_aspect", True)
            if keep:
                # 保持比例缩放至目标尺寸 (thumbnail 只缩不放, 这里手动计算以支持放大)
                scale = min(w / img.width, h / img.height) if img.width > 0 and img.height > 0 else 1.0
                new_w = max(1, round(img.width * scale))
                new_h = max(1, round(img.height * scale))
                return img.resize((new_w, new_h), Image.LANCZOS)
            return img.resize((w, h), Image.LANCZOS)

        elif inst.operation == "rotate":
            angle = _safe_float(p.get("angle"), 0.0)
            expand = p.get("expand", True)
            return img.rotate(angle, expand=expand, resample=Image.BICUBIC)

        elif inst.operation == "draw_text":
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            font = self._make_font(_safe_int(p.get("font_size"), 24))
            color = p.get("color", "#FF0000")
            text = str(p.get("text", ""))
            x, y = _safe_int(p.get("x"), 10), _safe_int(p.get("y"), 10)
            overlay_draw.text((x, y), text, fill=color, font=font)
            return Image.alpha_composite(img.convert("RGBA"), overlay)

        elif inst.operation == "draw_shape":
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            shape = p.get("shape", "rectangle")
            x, y = _safe_int(p.get("x"), 0), _safe_int(p.get("y"), 0)
            w, h = _safe_int(p.get("width"), 100), _safe_int(p.get("height"), 100)
            fill_val = p.get("fill", None)
            outline = p.get("color", "#FF0000")
            stroke_width = _safe_int(p.get("stroke_width"), 3)

            if shape == "rectangle":
                overlay_draw.rounded_rectangle(
                    [x, y, x + w, y + h], radius=6, fill=fill_val, outline=outline, width=stroke_width
                )
            elif shape == "circle":
                overlay_draw.ellipse([x, y, x + w, y + h], fill=fill_val, outline=outline, width=stroke_width)
            elif shape == "arrow":
                overlay_draw.line([(x, y), (x + w, y + h)], fill=outline, width=stroke_width)
                self._draw_arrow(overlay_draw, x, y, x + w, y + h, outline)
            return Image.alpha_composite(img.convert("RGBA"), overlay)

        elif inst.operation == "overlay":
            overlay_path = p.get("image_path", "")
            if not overlay_path or not Path(overlay_path).exists():
                return img
            overlay_img = Image.open(overlay_path).convert("RGBA")
            alpha = float(p.get("alpha") if p.get("alpha") is not None else 1.0)
            if alpha < 1.0:
                # 在原 alpha 通道基础上按比例缩放 (保留逐像素透明度分布)
                r, g, b, a = overlay_img.split()
                a = a.point(lambda x: int(x * alpha))
                overlay_img = Image.merge("RGBA", (r, g, b, a))
            ox, oy = _safe_int(p.get("x"), 0), _safe_int(p.get("y"), 0)
            img_rgba = img.convert("RGBA")
            img_rgba.paste(overlay_img, (ox, oy), overlay_img)
            return img_rgba

        elif inst.operation == "filter":
            filt = p.get("type", "blur")
            amount = _safe_float(p.get("amount"), 1.0)
            if filt == "blur":
                return img.filter(ImageFilter.GaussianBlur(radius=amount * 5))
            elif filt == "sharpen":
                for _ in range(int(amount)):
                    img = img.filter(ImageFilter.SHARPEN)
                return img
            elif filt == "grayscale":
                return img.convert("L").convert("RGBA")
            elif filt == "brightness":
                return ImageEnhance.Brightness(img).enhance(amount)
            elif filt == "contrast":
                return ImageEnhance.Contrast(img).enhance(amount)
            return img

        elif inst.operation == "adjust_color":
            brightness = _safe_float(p.get("brightness"), 1.0)
            contrast = _safe_float(p.get("contrast"), 1.0)
            saturation = _safe_float(p.get("saturation"), 1.0)
            img = ImageEnhance.Brightness(img).enhance(brightness)
            img = ImageEnhance.Contrast(img).enhance(contrast)
            img = ImageEnhance.Color(img).enhance(saturation)
            return img

        return img

    @staticmethod
    def _make_font(size: int) -> ImageFont.FreeTypeFont:
        """加载字体,失败时回退到默认字体"""
        for fp in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arial.ttf"]:
            if Path(fp).exists():
                return ImageFont.truetype(fp, size)
        return ImageFont.load_default()

    @staticmethod
    def _draw_arrow(draw_obj: ImageDraw.Draw, x1, y1, x2, y2, color, size=12):
        """绘制箭头头部"""
        angle = math.atan2(y2 - y1, x2 - x1)
        pts = [
            (x2, y2),
            (x2 - size * math.cos(angle - 0.5), y2 - size * math.sin(angle - 0.5)),
            (x2 - size * math.cos(angle + 0.5), y2 - size * math.sin(angle + 0.5)),
        ]
        draw_obj.polygon(pts, fill=color)

# ============================================================================
# LangChain 工具集
# ============================================================================

class VisualSkillTools:
    """LangChain 工具集 — 视觉技能

    组合 analyzer/parser/renderer/editor,对外提供 Agent 可用的工具列表。
    """

    def __init__(
        self,
        analyzer: ImageAnalyzer,
        parser: VisualRequirementParser,
        renderer: DiagramRenderer,
        editor: ImageEditor,
    ):
        self.analyzer = analyzer
        self.parser = parser
        self.renderer = renderer
        self.editor = editor

    # ── Tool: 分析图片 ──

    def analyze_image_tool(self, image_path: str, focus: Optional[str] = None) -> str:
        """分析一张图片,返回详细的文字描述。

        用于: 理解图片内容、提取文字、分析构图和颜色。

        Args:
            image_path: 图片文件路径
            focus: 分析重点 (可选), 如 "提取文字" 或 "分析构图"
        """
        result = self.analyzer.analyze(image_path, focus=focus)
        lines = [
            f"[IMG] 图片: {result.path}",
            f"[TXT] 概要: {result.summary}",
        ]
        if result.detailed_description:
            lines.append(f"[DOC] 详细描述: {result.detailed_description}")
        if result.text_content:
            lines.append(f"[TXT] 文字内容: {result.text_content}")
        if result.colors:
            lines.append(f"[Visual Skill] 主色调: {', '.join(result.colors)}")
        if result.composition:
            lines.append(f"[RULER] 构图: {result.composition}")
        if result.objects:
            obj_str = "; ".join(
                f"{o.get('name', '')}({o.get('position', '')})" for o in result.objects
            )
            lines.append(f"[SEARCH] 物体: {obj_str}")
        if result.suggested_edits:
            lines.append(f"[TIP] 编辑建议: {'; '.join(result.suggested_edits)}")
        return "\n".join(lines)

    # ── Tool: 解析绘图需求 ──

    def parse_drawing_requirement_tool(self, user_input: str) -> str:
        """解析用户的绘图需求,返回结构化的图表规格描述。

        用于: 用户说"画一个流程图"、"帮我做个架构图"等场景,
        先解析需求再调用 generate_diagram 生成。

        Args:
            user_input: 用户的绘图需求描述
        """
        spec = self.parser.parse_full(user_input)

        lines = [
            "[LIST] 解析结果:",
            f"  意图: {spec.intent.value}",
            f"  图表类型: {spec.diagram_type.value if spec.diagram_type else 'N/A'}",
            f"  标题: {spec.title}",
        ]
        if spec.elements:
            lines.append(f"  元素数量: {len(spec.elements)}")
            for e in spec.elements[:10]:
                lines.append(
                    f"    - [{e.get('id', '?')}] {e.get('label', '')} ({e.get('shape', 'rectangle')})"
                )
        if spec.relationships:
            lines.append(f"  关系数量: {len(spec.relationships)}")
            for r in spec.relationships[:10]:
                lines.append(f"    - {r.get('from', '?')} -> {r.get('to', '?')} : {r.get('label', '')}")
        if spec.style_notes:
            lines.append(f"  风格: {spec.style_notes}")
        if spec.color_palette:
            lines.append(f"  配色: {', '.join(spec.color_palette)}")
        mermaid = self.renderer.render_to_mermaid(spec)
        lines.append(f"\n[PIN] Mermaid 源码:\n```mermaid\n{mermaid}\n```")
        return "\n".join(lines)

    # ── Tool: 生成图表 ──

    def generate_diagram_tool(self, user_input: str, output_path: str = "D:/output_diagram.png") -> str:
        """根据用户需求生成图表 (PNG 图片)

        用于: 用户想创建流程图、架构图、时序图、ER图、思维导图等。

        Args:
            user_input: 图表需求描述 (如 "画一个用户登录流程图")
            output_path: 输出图片路径
        """
        spec = self.parser.parse_full(user_input)
        if spec.intent != VisualIntent.CREATE_DIAGRAM:
            return (
                f"[WARN] 输入似乎不是绘图需求 (检测到意图: {spec.intent.value})。"
                f"请提供绘图相关的描述。"
            )

        out = self.renderer.render(spec, output_path)
        mermaid = self.renderer.render_to_mermaid(spec)

        return (
            f"[OK] 图表已生成!\n"
            f"[FILE] 文件路径: {out}\n"
            f"[CHART] 图表标题: {spec.title}\n"
            f"[N] 元素: {len(spec.elements)} 个 | 关系: {len(spec.relationships)} 条\n"
            f"[Visual Skill] 风格: {spec.style_notes or '默认'}\n\n"
            f"[PIN] Mermaid 源码:\n```mermaid\n{mermaid}\n```"
        )

    # ── Tool: 对比图片 ──

    def compare_images_tool(self, paths: List[str], question: str = "请比较这些图片的异同") -> str:
        """对比多张图片,找出异同点。

        Args:
            paths: 图片文件路径列表
            question: 对比的具体问题 (可选)
        """
        return self.analyzer.compare(paths, question)

    # ── Tool: 编辑图片 ──

    def edit_image_tool(
        self,
        image_path: str,
        edit_description: str,
        output_path: str = "D:/edited_image.png",
    ) -> str:
        """编辑图片: 裁剪、缩放、旋转、标注、滤镜、叠加等

        用于: 用户说"把图片裁剪成正方形"、"加个文字水印"等。

        Args:
            image_path: 原图路径
            edit_description: 编辑需求描述 (如 "裁剪为 800x600 并添加标题文字")
            output_path: 输出路径
        """
        analysis = self.analyzer.analyze(image_path)

        if analysis.summary.startswith("["):
            return f"[ERR] {analysis.summary}"

        result = self.editor.execute_with_replan(
            image_path=image_path,
            model=self.analyzer.model,
            user_request=edit_description,
            analysis_summary=analysis.summary,
            output_path=output_path,
        )
        if result.success:
            return (
                f"[OK] 编辑完成!\n"
                f"[FILE] 保存至: {result.output_path}"
            )
        return f"[ERR] 编辑失败: {result.error}"

    # ── Tool: 提取图片文字 ──

    def extract_text_tool(self, image_path: str) -> str:
        """从图片中提取所有文字内容 (OCR)

        Args:
            image_path: 图片文件路径
        """
        text = self.analyzer.extract_text(image_path)
        if text:
            return f"[TXT] 提取的文字:\n---\n{text}\n---"
        return "[WARN] 未在图片中检测到文字。"

    # ── Tool: 批量生成图表 ──

    def batch_generate_diagrams_tool(
        self, requirements: List[str], output_dir: str = "D:/diagrams"
    ) -> str:
        """批量生成多个图表

        Args:
            requirements: 图表需求描述列表
            output_dir: 输出目录
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        results = []
        for i, req in enumerate(requirements):
            out = str(Path(output_dir) / f"diagram_{i + 1}.png")
            r = self.generate_diagram_tool(req, out)
            results.append(f"--- 图表 {i + 1} ---\n{r}")
        return "\n\n".join(results) if results else "没有生成任何图表。"

    # ── 构建工具列表 ──

    def build_tools(self) -> List[BaseTool]:
        """构建 LangChain 工具列表,供 Agent 使用"""
        return [
            StructuredTool.from_function(
                func=self.analyze_image_tool,
                name="analyze_image",
                description="分析一张图片,返回详细的文字描述。用于: 理解图片内容、提取文字、分析构图和颜色。",
            ),
            StructuredTool.from_function(
                func=self.parse_drawing_requirement_tool,
                name="parse_drawing_requirement",
                description="解析用户的绘图需求,返回结构化的图表规格 (含 Mermaid 代码)。",
            ),
            StructuredTool.from_function(
                func=self.generate_diagram_tool,
                name="generate_diagram",
                description="根据用户需求生成图表 PNG 图片。用于: 用户想创建流程图、架构图、时序图、ER图等。",
            ),
            StructuredTool.from_function(
                func=self.compare_images_tool,
                name="compare_images",
                description="对比多张图片,找出异同点。",
            ),
            StructuredTool.from_function(
                func=self.edit_image_tool,
                name="edit_image",
                description="编辑图片: 裁剪、缩放、旋转、标注、滤镜、叠加等。",
            ),
            StructuredTool.from_function(
                func=self.extract_text_tool,
                name="extract_text_from_image",
                description="从图片中提取所有文字内容 (OCR)。",
            ),
            StructuredTool.from_function(
                func=self.batch_generate_diagrams_tool,
                name="batch_generate_diagrams",
                description="批量生成多个图表。",
            ),
        ]


# ============================================================================
# Agent 集成
# ============================================================================

class VisualSkillAgent:
    """AI Visual Skill Agent using langchain >= 1.0 create_agent."""

    SYSTEM_PROMPT = """你是一个专业的 AI 视觉助手,具备以下能力:

1. **分析图片** — 使用 `analyze_image` 工具查看和理解任何图片的内容
2. **解析绘图需求** — 使用 `parse_drawing_requirement` 工具将用户的绘图想法转为结构化描述
3. **生成图表** — 使用 `generate_diagram` 工具创建流程图、架构图、思维导图、时序图、ER图等
4. **对比图片** — 使用 `compare_images` 工具比较多张图片的异同
5. **编辑图片** — 使用 `edit_image` 工具裁剪缩放标注滤镜处理图片
6. **提取文字** — 使用 `extract_text_from_image` 从图片中 OCR 提取文字
7. **批量生成** — 使用 `batch_generate_diagrams` 工具一次性生成多个图表

工作原则:
- 当用户表达了绘图视觉需求时,先用 `parse_drawing_requirement` 确认理解,再用 `generate_diagram` 生成
- 当用户上传了图片,先用 `analyze_image` 了解内容再决定后续操作
- 图表风格默认使用简洁专业的设计,中文字体,配色协调
- 如果需求不清楚,主动向用户确认细节(图表类型,包含哪些步骤组件,风格偏好等)
- 生成图表后,展示关键信息和 Mermaid 源代码,方便用户进一步调整
"""

    def __init__(
        self,
        model: BaseChatModel,
        tools: List[BaseTool],
        max_iterations: int = 50,
        verbose: bool = False,
        enable_memory: bool = True,
    ):
        if not LANGCHAIN_AVAILABLE:
            raise ImportError("需要 langchain: pip install langchain")
        self.model = model
        self.tools = tools
        self.max_iterations = max_iterations
        self.verbose = verbose

        # 多轮记忆: 使用 LangGraph MemorySaver, 同 thread_id 的会话共享历史
        checkpointer = None
        if enable_memory:
            try:
                from langgraph.checkpoint.memory import MemorySaver
                checkpointer = MemorySaver()
            except ImportError:
                logger.warning("未安装 langgraph, 多轮记忆不可用 (pip install langgraph)")

        self.executor = create_agent(
            model=model,
            tools=tools,
            system_prompt=self.SYSTEM_PROMPT,
            checkpointer=checkpointer,
        )

    def invoke(
        self,
        user_input: Union[str, Dict[str, Any]],
        thread_id: str = "default",
    ) -> Any:
        """接收自然语言输入,返回 Agent 执行结果

        Args:
            user_input: 字符串或含 messages 的 dict
            thread_id: 会话线程 ID, 同 ID 的多次 invoke 共享对话历史 (多轮记忆)
        """
        if isinstance(user_input, str):
            input_data = {"messages": [HumanMessage(content=user_input)]}
        elif isinstance(user_input, dict) and "input" in user_input:
            input_data = {"messages": [HumanMessage(content=user_input["input"])]}
        else:
            input_data = user_input
        config = {
            "recursion_limit": self.max_iterations,
            "configurable": {"thread_id": thread_id},
        }
        return self.executor.invoke(input_data, config=config)


def create_visual_agent(model: BaseChatModel, verbose: bool = False) -> VisualSkillAgent:
    """一行代码创建 AI 视觉 Skill Agent

    Args:
        model: LangChain 的 ChatModel (如 ChatAnthropic / ChatOpenAI)
        verbose: 是否打印详细日志

    Returns:
        配置完成的 VisualSkillAgent

    示例:
        from langchain_anthropic import ChatAnthropic
        from main import create_visual_agent

        model = ChatAnthropic(model="claude-sonnet-4-6")
        agent = create_visual_agent(model)

        # 分析图片
        agent.invoke("分析 D:/photo.jpg")

        # 生成图表
        agent.invoke("帮我画一个用户登录流程图")
    """
    analyzer = ImageAnalyzer(model)
    parser = VisualRequirementParser(model)
    renderer = DiagramRenderer()
    editor = ImageEditor()

    skill_tools = VisualSkillTools(analyzer, parser, renderer, editor)
    tools = skill_tools.build_tools()

    return VisualSkillAgent(model=model, tools=tools, verbose=verbose)


# ============================================================================
# 便捷函数 (无 Agent 开销,直接调用)
# ============================================================================

def quick_analyze_image(
    model: BaseChatModel, image_path: str, focus: Optional[str] = None
) -> ImageAnalysis:
    """快速分析一张图片 (无需创建 Agent)"""
    return ImageAnalyzer(model).analyze(image_path, focus=focus)


def quick_generate_diagram(
    model: BaseChatModel,
    description: str,
    output_path: str = "D:/output_diagram.png",
) -> str:
    """快速生成一张图表 (无需创建 Agent)"""
    parser = VisualRequirementParser(model)
    renderer = DiagramRenderer()
    spec = parser.parse_full(description)
    return renderer.render(spec, output_path)


def quick_edit_image(
    model: BaseChatModel,
    image_path: str,
    edit_description: str,
    output_path: str = "D:/edited_image.png",
) -> EditResult:
    """快速编辑一张图片 (无需创建 Agent, 支持几何操作后重新规划)"""
    analyzer = ImageAnalyzer(model)
    editor = ImageEditor()
    analysis = analyzer.analyze(image_path)
    return editor.execute_with_replan(
        image_path=image_path,
        model=model,
        user_request=edit_description,
        analysis_summary=analysis.summary,
        output_path=output_path,
    )

# ============================================================================
# 命令行接口 & 测试
# ============================================================================

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("  [Visual Skill] AI 视觉技能模块")
    print("=" * 60)
    print()
    print("  核心组件:")
    print("    1. VisualRequirementParser   需求解析器 (NL -> VisualSpec)")
    print("    2. DiagramRenderer           图表渲染器 (VisualSpec -> PNG)")
    print("    3. ImageAnalyzer             图片分析器 (PNG -> ImageAnalysis)")
    print("    4. ImageEditor               图片编辑器 (PNG + 指令 -> PNG)")
    print("    5. VisualSkillAgent          Agent 集成 (LangChain)")
    print()
    print("  快速入口:")
    print("    create_visual_agent(model)   一行创建完整 Agent")
    print("    quick_analyze_image(...)     快速分析图片")
    print("    quick_generate_diagram(...)  快速生成图表")
    print("    quick_edit_image(...)        快速编辑图片")
    print()
    print("  使用示例:")
    print("    from langchain_anthropic import ChatAnthropic")
    print("    from main import create_visual_agent")
    print("    model = ChatAnthropic(model='claude-sonnet-4-6')")
    print("    agent = create_visual_agent(model)")
    print("    agent.invoke('帮我画一个用户登录流程图')")
    print()
    print("  无需 LLM 的离线测试:")
    print("    python main.py test_render   测试图表渲染")
    print("    python main.py test_edit     测试图片编辑")
    print()

    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == "test_render":
            # 测试渲染
            print("[测试] 渲染一个示例流程图...")
            spec = VisualSpec(
                intent=VisualIntent.CREATE_DIAGRAM,
                diagram_type=DiagramType.FLOWCHART,
                title="用户登录流程",
                elements=[
                    {"id": "start", "label": "开始", "shape": "ellipse",
                     "x": 0.5, "y": 0.05, "width": 100, "height": 50,
                     "style": {"fill": "#50C878"}},
                    {"id": "input", "label": "输入用户名密码", "shape": "parallelogram",
                     "x": 0.5, "y": 0.2, "width": 150, "height": 60,
                     "style": {"fill": "#4A90D9"}},
                    {"id": "verify", "label": "验证身份", "shape": "diamond",
                     "x": 0.5, "y": 0.4, "width": 120, "height": 80,
                     "style": {"fill": "#F5A623"}},
                    {"id": "success", "label": "登录成功", "shape": "rectangle",
                     "x": 0.5, "y": 0.65, "width": 120, "height": 60,
                     "style": {"fill": "#50C878"}},
                    {"id": "fail", "label": "提示错误", "shape": "rectangle",
                     "x": 0.8, "y": 0.4, "width": 100, "height": 50,
                     "style": {"fill": "#FF6B6B"}},
                    {"id": "end", "label": "结束", "shape": "ellipse",
                     "x": 0.5, "y": 0.85, "width": 100, "height": 50,
                     "style": {"fill": "#9B9B9B"}},
                ],
                relationships=[
                    {"from": "start", "to": "input", "label": ""},
                    {"from": "input", "to": "verify", "label": "提交"},
                    {"from": "verify", "to": "success", "label": "通过"},
                    {"from": "verify", "to": "fail", "label": "失败"},
                    {"from": "fail", "to": "input", "label": "重试"},
                    {"from": "success", "to": "end", "label": ""},
                ],
                style_notes="简洁专业风格,蓝绿配色",
                color_palette=["#4A90D9", "#50C878", "#F5A623", "#FF6B6B", "#F5F5F5"],
            )
            renderer = DiagramRenderer()
            out = renderer.render(spec)
            print(f"  输出: {out}")
            print(f"  Mermaid 源码:\n{renderer.render_to_mermaid(spec)}")

        elif cmd == "test_edit":
            # 测试编辑
            print("[测试] 图片编辑...")
            img = Image.new("RGB", (400, 300), "#F0F0F0")
            test_path = "D:/test_original.png"
            img.save(test_path)
            print(f"  已创建测试图片: {test_path}")

            editor = ImageEditor()
            result = editor.execute(
                test_path,
                instructions=[
                    EditInstruction("draw_text", {
                        "text": "Hello Visual Skill!", "x": 50, "y": 50,
                        "font_size": 28, "color": "#333333",
                    }),
                    EditInstruction("draw_shape", {
                        "shape": "rectangle", "x": 40, "y": 100,
                        "width": 200, "height": 100, "color": "#4A90D9",
                        "fill": "#4A90D940",
                    }),
                    EditInstruction("draw_shape", {
                        "shape": "circle", "x": 280, "y": 100,
                        "width": 80, "height": 80, "color": "#FF6B6B",
                        "fill": "#FF6B6B40",
                    }),
                    EditInstruction("draw_shape", {
                        "shape": "arrow", "x": 240, "y": 140,
                        "width": 40, "height": 0, "color": "#333333",
                        "stroke_width": 3,
                    }),
                ],
                output_path="D:/test_edited.png",
            )
            print(f"  编辑结果: {'成功' if result.success else '失败'}, 输出: {result.output_path}")

        else:
            print(f"  未知命令: {cmd}")
            print("  可用命令: test_render, test_edit")
