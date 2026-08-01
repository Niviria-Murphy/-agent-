---
name: visual-skill
description: "分析图片内容、OCR 提取文字、对比多张图片、生成流程图/架构图/时序图/ER图/思维导图等 PNG 图表(含 Mermaid 源码)、编辑图片(裁剪/缩放/旋转/标注/滤镜/叠加)。当用户要求看图、识图、画图、做图表、改图时使用。调用方式: python scripts/visual_skill.py <子命令>, 详见正文。"
description_zh: "AI 视觉技能:图片分析/OCR/多图对比/图表生成/图片编辑"
version: 1.0.0
allowed-tools: Bash,Read,Write
---

# AI Visual Skill

通过 CLI 调用视觉模型, 完成 **图片分析 / 图表生成 / 图片编辑 / OCR / 多图对比**。

## 适用场景

| 用户需求 | 使用命令 |
|---|---|
| 看一张图片、描述内容、分析构图 | `analyze` |
| 提取图片中的文字 (OCR) | `extract-text` |
| 对比多张图片的异同 | `compare` |
| 画流程图、架构图、时序图、ER图、思维导图 | `generate` |
| 一次画多张图 | `batch` |
| 裁剪、缩放、旋转、加文字/形状标注、滤镜、叠加水印 | `edit` |

## 环境准备 (首次使用前检查)

1. 安装依赖: `pip install -r requirements.txt`
2. 配置模型环境变量 (**模型必须支持视觉输入**):

| 环境变量 | 说明 |
|---|---|
| `VISUAL_SKILL_PROVIDER` | `anthropic` (默认) 或 `openai` |
| `VISUAL_SKILL_MODEL` | 模型名, 默认 `claude-sonnet-4-6` / `gpt-4o` |
| `ANTHROPIC_API_KEY` | provider=anthropic 时必填 |
| `OPENAI_API_KEY` | provider=openai 时必填 |
| `OPENAI_BASE_URL` | 可选, openai 兼容网关 (deepseek/qwen/本地网关) |

## 命令速查

在 `scripts/` 目录下执行 (或用绝对路径调用):

```bash
# 分析图片
python visual_skill.py analyze --path photo.png --focus "提取文字" --json

# 生成图表 (输出 PNG + Mermaid 源码)
python visual_skill.py generate --desc "用户登录流程图" --out ./visual_output/login.png --json

# 编辑图片
python visual_skill.py edit --path a.png --desc "左上角加文字水印'机密'" --out ./visual_output/b.png --json

# OCR
python visual_skill.py extract-text --path a.png --json

# 对比图片
python visual_skill.py compare --paths a.png,b.png --question "哪张构图更好" --json

# 批量生成
python visual_skill.py batch --desc "登录流程图" --desc "系统架构图" --out-dir ./visual_output/diagrams --json
```

## 调用规则 (Agent 必读)

1. **必须加 `--json`**: 输出为 `{"ok": true, "data": {...}}` 或 `{"ok": false, "error": "..."}`, 便于解析。
2. **退出码**: `0` 成功 | `1` 运行错误 | `2` 参数错误 | `3` 配置错误 (缺依赖/缺 API key)。非 0 时把 `error` 内容如实告知用户, 不要编造结果。
3. **输出路径**: 默认写入 `./visual_output/` (相对当前工作目录), 可用 `--out` / `--out-dir` 覆盖; 保存格式按扩展名决定 (`.png` 保留透明, `.jpg` 自动白底)。
4. **generate 成功后**: 把输出文件路径和 `data.mermaid` 源码一起展示给用户, 方便二次编辑。
5. **edit 的坐标**: LLM 基于原图尺寸规划像素坐标, 描述需求时尽量具体 (位置、大小、颜色、文字内容)。
6. 退出码为 3 时, 按"环境准备"一节引导用户安装依赖或配置 API key, 不要重试。

更多细节 (坐标系约定、常见错误、参数说明) 见 `references/usage.md`。
