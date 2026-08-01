# Visual Skill 使用细节

## 坐标系约定 (重要)

图表元素 (`generate`) 与图片编辑 (`edit`) 使用不同的坐标系:

**图表元素** (由 LLM 生成, 无需手动指定):
- `x`, `y`: **归一化比例** (0.0~1.0), 相对画布宽高, 表示元素**中心点**
- `width`, `height`: **像素**
- 元素 y 坐标会被自动钳制到标题区以下, 不会与标题重叠

**图片编辑** (`edit`):
- LLM 会先读取原图的**实际像素宽高**, 再据此规划 crop/draw 的像素坐标
- 多步编辑按顺序执行; `resize`/`rotate` 会改变画布, 后续步骤的坐标基于**编辑前**的分析, 复杂需求建议拆成多次 `edit` 调用

## 输出格式

- 保存格式由扩展名决定: `.png` (保留透明通道) / `.jpg` (自动白底合成) / `.webp` / `.bmp` / `.gif`
- 未知扩展名按 PNG 保存
- 图表渲染先画节点、再画边界到边界的连线, 箭头不会插入节点内部

## Mermaid 导出

- `generate` 的 `data.mermaid` 可直接粘贴到支持 Mermaid 的渲染器
- 节点 ID 会被清洗 (非法字符→下划线), label 中的 `[ ] { } |` 会转义
- 当前完整支持: flowchart; sequence / erDiagram 输出基础骨架

## 常见错误与处理

| 现象 | 原因 | 处理 |
|---|---|---|
| 退出码 3, 提示未设置 API key | 环境变量缺失 | 按 SKILL.md "环境准备" 配置 |
| 退出码 3, 提示缺少依赖 | provider 包未安装 | `pip install langchain-anthropic` 或 `langchain-openai` |
| 分析结果为空/乱说 | 模型不支持视觉输入 | 换支持图片的模型 (如 claude-sonnet-4-6 / gpt-4o) |
| 中文显示为方框 | 系统无中文字体 | Windows 自动用微软雅黑; Linux 安装 Noto Sans CJK |
| `edit` 提示"未能解析出有效的编辑步骤" | 需求描述太模糊 | 具体描述操作、位置、尺寸、颜色、文字 |
| `generate` 提示"不是绘图需求" | 意图识别为非绘图 | 明确说明要画什么图、包含哪些节点和关系 |
| 大图响应慢/报错 | base64 全量编码, 无大小限制 | 先用 `edit` 缩放图片再分析 |

## 完整示例

```bash
# 1. 生成一张流程图
python visual_skill.py generate --desc "电商下单流程: 用户下单 -> 库存校验 -> 支付 -> 发货, 库存不足则提示" --json

# 2. 分析生成的图
python visual_skill.py analyze --path ./visual_output/output_diagram.png --json

# 3. 在图上加水印
python visual_skill.py edit --path ./visual_output/output_diagram.png --desc "右下角加半透明文字 '内部资料'" --out ./visual_output/marked.png --json
```

## 库方式调用 (进阶)

`scripts/visual_core.py` 可作为 Python 库直接 import, 提供:

- `ImageAnalyzer(model)` — 图片分析 / OCR / 对比 / 缓存
- `VisualRequirementParser(model)` — 自然语言 → VisualSpec
- `DiagramRenderer()` — VisualSpec → PNG / Mermaid
- `ImageEditor()` — 指令式图片编辑 (`EditInstruction`)
- `VisualSkillTools` / `create_visual_agent(model)` — 嵌入自有 LangChain Agent 的工具集
