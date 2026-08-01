# -*- coding: utf-8 -*-
"""visual_skill -- AI 视觉技能 CLI 入口

供 workbuddy / CodeBuddy 等 Agent 通过 Bash 调用:

    python visual_skill.py analyze       --path photo.png [--focus "提取文字"] [--json]
    python visual_skill.py generate      --desc "用户登录流程图" [--out ./visual_output/diagram.png] [--json]
    python visual_skill.py edit          --path a.png --desc "加文字水印" [--out ./visual_output/edited.png] [--json]
    python visual_skill.py extract-text  --path a.png [--json]
    python visual_skill.py compare       --paths a.png,b.png [--question "..."] [--json]
    python visual_skill.py batch         --desc "登录流程图" --desc "系统架构图" [--out-dir ./visual_output/diagrams] [--json]

模型配置 (环境变量, 模型必须支持视觉输入):

    VISUAL_SKILL_PROVIDER   anthropic (默认) | openai
    VISUAL_SKILL_MODEL      模型名 (如 claude-sonnet-4-6 / gpt-4o)
    ANTHROPIC_API_KEY       provider=anthropic 时必填
    OPENAI_API_KEY          provider=openai 时必填
    OPENAI_BASE_URL         可选, openai 兼容网关 (deepseek / qwen / 本地网关)

退出码: 0 成功 | 1 运行错误 | 2 参数错误 | 3 配置错误
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import visual_core as vc

DEFAULT_OUT_DIR = "./visual_output"


class SkillError(Exception):
    """技能调用错误, message 会原样反馈给调用方"""

    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


# ──────────────────────────────────────────────
# 路径沙箱
# ──────────────────────────────────────────────

def _allowed_roots() -> list:
    """读取 VISUAL_SKILL_ROOT (冒号/分号分隔的多根目录), 默认允许当前工作目录"""
    raw = os.environ.get("VISUAL_SKILL_ROOT", "")
    sep = ";" if os.name == "nt" else ":"
    roots = [Path(p).resolve() for p in raw.split(sep) if p.strip()]
    if not roots:
        roots = [Path.cwd().resolve()]
    return roots


def _resolve_safe_path(path: str, for_write: bool = False) -> str:
    """校验路径在 VISUAL_SKILL_ROOT 允许的根目录内, 拒绝 .. 逃逸和越界绝对路径

    for_write=True 时, 路径不存在会自动创建父目录; for_write=False 时要求路径存在。
    """
    if not path or not path.strip():
        raise SkillError("路径不能为空", 2)

    target = Path(path).resolve()
    roots = _allowed_roots()

    # 检查是否在任一允许根下
    inside = False
    for root in roots:
        try:
            target.relative_to(root)
            inside = True
            break
        except ValueError:
            continue

    if not inside:
        roots_str = "; ".join(str(r) for r in roots)
        raise SkillError(
            f"路径越界 (不在允许目录内): {path}\n允许的根目录: {roots_str}",
            2,
        )

    if for_write:
        target.parent.mkdir(parents=True, exist_ok=True)
    elif not target.exists():
        raise SkillError(f"路径不存在: {path}", 2)

    return str(target)


def _safe_input_path(path: str) -> str:
    return _resolve_safe_path(path, for_write=False)


def _safe_output_path(path: str) -> str:
    return _resolve_safe_path(path, for_write=True)


# ──────────────────────────────────────────────
# 模型工厂
# ──────────────────────────────────────────────

def create_model():
    """按环境变量创建 LangChain 聊天模型 (需支持视觉输入)"""
    if not vc.LANGCHAIN_AVAILABLE:
        raise SkillError("缺少依赖: pip install langchain langchain-core", 3)

    provider = os.environ.get("VISUAL_SKILL_PROVIDER", "anthropic").lower()
    model_name = os.environ.get("VISUAL_SKILL_MODEL")

    if provider == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SkillError("未设置 ANTHROPIC_API_KEY 环境变量 (VISUAL_SKILL_PROVIDER=anthropic)", 3)
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            raise SkillError("缺少依赖: pip install langchain-anthropic", 3)
        return ChatAnthropic(model=model_name or "claude-sonnet-4-6")

    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise SkillError("未设置 OPENAI_API_KEY 环境变量 (VISUAL_SKILL_PROVIDER=openai)", 3)
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise SkillError("缺少依赖: pip install langchain-openai", 3)
        kwargs: dict = {"model": model_name or "gpt-4o"}
        if os.environ.get("OPENAI_BASE_URL"):
            kwargs["base_url"] = os.environ["OPENAI_BASE_URL"]
        return ChatOpenAI(**kwargs)

    raise SkillError(f"不支持的 VISUAL_SKILL_PROVIDER: {provider} (可选: anthropic / openai)", 3)


# ──────────────────────────────────────────────
# 输出
# ──────────────────────────────────────────────

def emit(args: argparse.Namespace, data, text: str) -> int:
    if getattr(args, "json", False):
        print(json.dumps({"ok": True, "data": data}, ensure_ascii=False, indent=2))
    else:
        print(text)
    return 0


def fail(args: argparse.Namespace, message: str, code: int) -> int:
    if getattr(args, "json", False):
        print(json.dumps({"ok": False, "error": message}, ensure_ascii=False))
    else:
        print(f"[错误] {message}", file=sys.stderr)
    return code


# ──────────────────────────────────────────────
# 子命令
# ──────────────────────────────────────────────

def cmd_analyze(args) -> int:
    model = create_model()
    safe_path = _safe_input_path(args.path)
    result = vc.ImageAnalyzer(model).analyze(safe_path, focus=args.focus)
    if result.summary.startswith("["):
        raise SkillError(f"图片分析失败: {result.summary}", 1)
    data = dataclasses.asdict(result)
    data.pop("raw_response", None)
    lines = [f"图片: {result.path}", f"概要: {result.summary}"]
    if result.detailed_description:
        lines.append(f"详细描述: {result.detailed_description}")
    if result.text_content:
        lines.append(f"文字内容: {result.text_content}")
    if result.colors:
        lines.append(f"主色调: {', '.join(result.colors)}")
    if result.composition:
        lines.append(f"构图: {result.composition}")
    if result.suggested_edits:
        lines.append(f"编辑建议: {'; '.join(result.suggested_edits)}")
    return emit(args, data, "\n".join(lines))


def cmd_generate(args) -> int:
    model = create_model()
    parser = vc.VisualRequirementParser(model)
    renderer = vc.DiagramRenderer()
    spec = parser.parse_full(args.desc)
    if spec.intent != vc.VisualIntent.CREATE_DIAGRAM:
        raise SkillError(f"输入似乎不是绘图需求 (检测到意图: {spec.intent.value}), 请提供绘图相关的描述", 1)
    out = renderer.render(spec, _safe_output_path(args.out))
    mermaid = renderer.render_to_mermaid(spec)
    data = {
        "output": out,
        "title": spec.title,
        "diagram_type": spec.diagram_type.value if spec.diagram_type else "custom",
        "elements": len(spec.elements),
        "relationships": len(spec.relationships),
        "mermaid": mermaid,
    }
    text = (
        f"图表已生成!\n"
        f"文件路径: {out}\n"
        f"图表标题: {spec.title}\n"
        f"元素: {len(spec.elements)} 个 | 关系: {len(spec.relationships)} 条\n"
        f"风格: {spec.style_notes or '默认'}\n\n"
        f"Mermaid 源码:\n```mermaid\n{mermaid}\n```"
    )
    return emit(args, data, text)


def cmd_edit(args) -> int:
    model = create_model()
    safe_in = _safe_input_path(args.path)
    safe_out = _safe_output_path(args.out)
    result = vc.quick_edit_image(model, safe_in, args.desc, safe_out)
    if not result.success:
        raise SkillError(f"图片编辑失败: {result.error}", 1)
    data = {"output": result.output_path}
    text = f"编辑完成!\n保存至: {result.output_path}"
    return emit(args, data, text)


def cmd_extract_text(args) -> int:
    model = create_model()
    safe_path = _safe_input_path(args.path)
    text = vc.ImageAnalyzer(model).extract_text(safe_path)
    if not text:
        raise SkillError("未在图片中检测到文字 (或图片无法读取)", 1)
    return emit(args, {"text": text}, text)


def cmd_compare(args) -> int:
    paths = [p.strip() for p in args.paths.split(",") if p.strip()]
    if len(paths) < 2:
        raise SkillError("compare 至少需要 2 张图片 (--paths a.png,b.png)", 2)
    safe_paths = [_safe_input_path(p) for p in paths]
    model = create_model()
    raw = vc.ImageAnalyzer(model).compare(safe_paths, args.question)
    if raw.startswith("[ERR]"):
        raise SkillError(raw, 1)
    return emit(args, {"comparison": raw}, raw)


def cmd_batch(args) -> int:
    model = create_model()
    parser = vc.VisualRequirementParser(model)
    renderer = vc.DiagramRenderer()
    out_dir = Path(_safe_output_path(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    items, ok_count = [], 0
    for i, desc in enumerate(args.desc, 1):
        out = str(out_dir / f"diagram_{i}.png")
        try:
            spec = parser.parse_full(desc)
            if spec.intent != vc.VisualIntent.CREATE_DIAGRAM:
                items.append({"desc": desc, "ok": False, "error": f"不是绘图需求 (意图: {spec.intent.value})"})
                continue
            renderer.render(spec, out)
            items.append({"desc": desc, "ok": True, "output": out, "title": spec.title})
            ok_count += 1
        except Exception as e:
            items.append({"desc": desc, "ok": False, "error": f"{type(e).__name__}: {e}"})

    data = {"total": len(args.desc), "succeeded": ok_count, "items": items}
    lines = [f"批量生成完成: {ok_count}/{len(args.desc)} 成功"]
    for it in items:
        if it["ok"]:
            lines.append(f"  [OK] {it['title']} -> {it['output']}")
        else:
            lines.append(f"  [FAIL] {it['desc']}: {it['error']}")
    return emit(args, data, "\n".join(lines))


# ──────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visual_skill",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument("--json", action="store_true", help="以 JSON 输出 (Agent 调用时必须使用)")

    sp = sub.add_parser("analyze", help="分析图片内容")
    sp.add_argument("--path", required=True, help="图片文件路径")
    sp.add_argument("--focus", default=None, help="分析重点, 如 '提取文字' '分析构图'")
    add_common(sp)
    sp.set_defaults(func=cmd_analyze)

    sp = sub.add_parser("generate", help="生成图表 PNG + Mermaid 源码")
    sp.add_argument("--desc", required=True, help="图表需求描述, 如 '用户登录流程图'")
    sp.add_argument("--out", default=f"{DEFAULT_OUT_DIR}/output_diagram.png", help="输出图片路径")
    add_common(sp)
    sp.set_defaults(func=cmd_generate)

    sp = sub.add_parser("edit", help="编辑图片 (裁剪/缩放/旋转/标注/滤镜/叠加)")
    sp.add_argument("--path", required=True, help="原图路径")
    sp.add_argument("--desc", required=True, help="编辑需求描述")
    sp.add_argument("--out", default=f"{DEFAULT_OUT_DIR}/edited_image.png", help="输出路径")
    add_common(sp)
    sp.set_defaults(func=cmd_edit)

    sp = sub.add_parser("extract-text", help="OCR 提取图片中的文字")
    sp.add_argument("--path", required=True, help="图片文件路径")
    add_common(sp)
    sp.set_defaults(func=cmd_extract_text)

    sp = sub.add_parser("compare", help="对比多张图片")
    sp.add_argument("--paths", required=True, help="逗号分隔的图片路径, 至少 2 张")
    sp.add_argument("--question", default="请比较这些图片的异同", help="对比的具体问题")
    add_common(sp)
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("batch", help="批量生成图表 (--desc 可传入多次)")
    sp.add_argument("--desc", action="append", required=True, help="图表需求描述, 可多次传入")
    sp.add_argument("--out-dir", default=f"{DEFAULT_OUT_DIR}/diagrams", help="输出目录")
    add_common(sp)
    sp.set_defaults(func=cmd_batch)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except SkillError as e:
        return fail(args, str(e), e.code)
    except KeyboardInterrupt:
        return fail(args, "用户中断", 130)
    except Exception as e:
        return fail(args, f"{type(e).__name__}: {e}", 1)


if __name__ == "__main__":
    sys.exit(main())
