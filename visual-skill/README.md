# Visual Skill

让大语言模型拥有"看图、画图、改图"能力的 AI 视觉技能包。

基于 **LangChain + Pillow**, 通过视觉语言模型 (VLM) 实现: **图片分析、OCR 文字提取、多图对比、图表生成 (PNG + Mermaid)、自然语言图片编辑**。既可以作为命令行工具独立使用, 也可以作为 Skill 接入 CodeBuddy / workbuddy 等 AI Agent, 或作为 Python 库嵌入你自己的 Agent。

## 功能特性

| 能力 | 说明 |
|---|---|
| 图片分析 | 内容描述、物体识别、构图/配色分析、编辑建议 |
| OCR | 提取截图、扫描件、海报中的文字 |
| 多图对比 | 设计稿对比、修改前后 diff、共同特征提取 |
| 图表生成 | 流程图、架构图、时序图、ER图、思维导图等, 输出 PNG + Mermaid 源码 |
| 图片编辑 | 裁剪、缩放、旋转、文字/形状/箭头标注、滤镜、叠加(水印)、调色 |
| 批量生成 | 一次产出多张图表 |

核心特点:

- **渲染可控**: 图表节点/连线由 Pillow 精确绘制 (边界到边界连线、箭头、标题防重叠), 不依赖模型"画"像素
- **Agent 友好**: 全部命令支持 `--json` 输出 + 规范退出码, 附带标准 `SKILL.md`, 可直接被 Agent 技能体系识别
- **健壮**: LLM 输出经多层 JSON 兜底解析, 非法参数安全降级, 单个元素绘制失败不影响整图

## 目录结构

```
visual-skill/
├── SKILL.md                 # Agent 技能入口 (frontmatter + 调用规则)
├── requirements.txt
├── scripts/
│   ├── visual_skill.py      # CLI 入口 (6 个子命令)
│   └── visual_core.py       # 核心库 (分析/解析/渲染/编辑)
└── references/
    └── usage.md             # 坐标系约定、常见错误、进阶用法
```

## 安装

要求 **Python 3.10+**:

```bash
pip install -r requirements.txt
```

## 配置

通过环境变量配置模型 (**模型必须支持视觉输入**):

| 环境变量 | 说明 | 示例 |
|---|---|---|
| `VISUAL_SKILL_PROVIDER` | 模型提供商: `anthropic` (默认) 或 `openai` | `anthropic` |
| `VISUAL_SKILL_MODEL` | 模型名 | `claude-sonnet-4-6` / `gpt-4o` |
| `ANTHROPIC_API_KEY` | provider=anthropic 时必填 | `sk-ant-...` |
| `OPENAI_API_KEY` | provider=openai 时必填 | `sk-...` |
| `OPENAI_BASE_URL` | 可选, openai 兼容网关 (deepseek/qwen/本地) | `https://api.deepseek.com` |

Windows (PowerShell):

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

Linux/macOS:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

## 快速开始

### 命令行 (CLI)

```bash
cd scripts

# 分析图片
python visual_skill.py analyze --path photo.png --focus "提取文字" --json

# 生成图表 (输出 PNG + Mermaid 源码)
python visual_skill.py generate --desc "电商下单流程: 下单 -> 库存校验 -> 支付 -> 发货" --json

# 编辑图片
python visual_skill.py edit --path a.png --desc "裁剪成正方形, 右下角加半透明文字'内部资料'" --out b.png --json

# OCR 提取文字
python visual_skill.py extract-text --path screenshot.png --json

# 对比多张图片
python visual_skill.py compare --paths v1.png,v2.png --question "哪版布局更清晰" --json

# 批量生成图表
python visual_skill.py batch --desc "登录流程图" --desc "系统架构图" --out-dir ./out --json
```

**退出码**: `0` 成功 | `1` 运行错误 | `2` 参数错误 | `3` 配置错误 (缺依赖/API key)

**输出**: 默认写入 `./visual_output/` (相对当前目录), 可用 `--out` / `--out-dir` 覆盖; 保存格式按扩展名决定 (`.png` 保留透明, `.jpg` 自动白底合成)。

### Python 库

```python
from langchain_anthropic import ChatAnthropic
import sys
sys.path.insert(0, "scripts")
from visual_core import quick_generate_diagram, quick_analyze_image

model = ChatAnthropic(model="claude-sonnet-4-6")

# 生成图表
out = quick_generate_diagram(model, "用户注册流程图", "./register.png")

# 分析图片
result = quick_analyze_image(model, "./register.png")
print(result.summary)
```

### 作为 Agent 技能

本项目包含标准 `SKILL.md`, 将整个 `visual-skill/` 目录复制到 Agent 的技能加载目录 (如 `~/.codebuddy/skills/`) 即可被自动识别。Agent 会按照 SKILL.md 中的规则通过 Bash 调用 CLI。

也可以把 `visual_core.py` 中的工具集直接挂到你自己的 LangChain Agent:

```python
from visual_core import create_visual_agent

agent = create_visual_agent(model)
result = agent.invoke("帮我画一个微服务架构图, 包含网关、用户服务、订单服务")
```

## 工作原理

```
自然语言需求 ──> VisualRequirementParser ──> VisualSpec (结构化规格)
                                                   │
                                                   v
                                     DiagramRenderer ──> PNG + Mermaid
图片 ──> ImageAnalyzer (VLM) ──> ImageAnalysis (结构化分析)
图片 + 编辑需求 ──> LLM 规划编辑步骤 ──> ImageEditor (Pillow) ──> 结果图
```

关键点: 图表不是让模型直接"画"的——模型只负责产出**结构化规格** (元素/关系/样式), 渲染由 Pillow 确定性完成, 因此输出稳定、可复现、文字不错乱。

## 已知限制

- 图片以 base64 全量编码发送给模型, 超大图片建议先缩放
- 图片编辑的多步操作基于编辑前的图片规划, 涉及"先缩放再标注"的复杂需求建议拆成多次调用
- `resize` 保持比例时只支持缩小 (Pillow `thumbnail` 语义)
- 时序图/ER 图的 Mermaid 导出为基础骨架

## 贡献

欢迎 Issue 和 PR。提交前请确保:

1. `python -c "import ast; ast.parse(open('scripts/visual_core.py', encoding='utf-8').read())"` 通过
2. 离线冒烟: 在 `scripts/` 下运行渲染/编辑测试不依赖 API key 的部分可正常工作
3. 不引入新的硬编码绝对路径

## License

尚未选择开源协议。建议 [MIT](https://choosealicense.com/licenses/mit/)(宽松) 或 [Apache-2.0](https://choosealicense.com/licenses/apache-2.0/)(含专利授权), 在仓库根目录添加对应 `LICENSE` 文件即可。
