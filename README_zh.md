# 深度研究

一个基于 **LangGraph** 构建的精简、开源深度研究智能体。

支持多种大语言模型提供商、多种搜索后端、并行子智能体研究以及 MCP 工具集成。

## 架构

```
主图
├── clarify_with_user         — 必要时提出澄清问题
├── write_research_brief      — 将用户输入转化为研究简报
├── research_supervisor       — 监督者子图
│   ├── supervisor                — 规划并委派研究主题
│   └── supervisor_tools          — 执行委派（并行研究者）
│       └── researcher_subgraph   — N 个并行实例
│           ├── researcher            — 调用搜索工具
│           ├── researcher_tools      — 执行工具调用
│           └── compress_research     — 压缩研究发现
└── final_report_generation   — 综合所有发现生成报告
```

## 快速开始

### 1. 克隆并设置

```bash
cd E:\MyHub\DeepResearch

# 创建虚拟环境
uv venv
.venv\Scripts\activate

# 安装依赖
uv pip install -e .
```

### 2. 配置环境

```bash
cp .env.example .env
# 编辑 .env 文件，填入你的 API 密钥
```

### 3. 使用 LangGraph Studio 运行

```bash
uvx --refresh --from "langgraph-cli[inmem]" --with-editable . --python 3.11 langgraph dev --allow-blocking
```

然后在浏览器中打开 Studio UI：`https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`

## 配置

所有设置均可通过 `.env` 文件、LangGraph Studio UI 或直接在 `src/deep_research/configuration.py` 中进行配置。

### 模型

| 设置 | 默认值 | 用途 |
|------|--------|------|
| `research_model` | `openai:gpt-4.1` | 驱动监督者和研究者 |
| `summarization_model` | `openai:gpt-4.1-mini` | 总结搜索结果 |
| `compression_model` | `openai:gpt-4.1` | 压缩研究者发现 |
| `final_report_model` | `openai:gpt-4.1` | 撰写最终报告 |

### 搜索

| 设置 | 默认值 | 可选值 |
|------|--------|--------|
| `search_api` | `tavily` | `tavily`, `openai`, `anthropic`, `none` |

### 研究预算

| 设置 | 默认值 | 描述 |
|------|--------|------|
| `max_concurrent_research_units` | 5 | 每次迭代的并行子智能体数量 |
| `max_researcher_iterations` | 6 | 最大监督者迭代次数 |
| `max_react_tool_calls` | 10 | 每个研究者的最大工具调用次数 |

## MCP 集成

在 LangGraph Studio 配置中添加 MCP 服务器：

```json
{
  "mcp_config": {
    "url": "https://your-mcp-server.com",
    "tools": ["tool_name_1", "tool_name_2"]
  },
  "mcp_prompt": "关于 MCP 工具的额外指令。"
}
```

## 项目结构

```
src/deep_research/
├── __init__.py
├── configuration.py   — 所有可配置设置
├── state.py           — 状态定义和结构化输出
├── prompts.py         — 系统提示词和模板
├── tools.py           — 搜索工具、think_tool、MCP 加载器
├── utils.py           — 辅助函数（API 密钥、令牌限制等）
└── graph.py           — 主 LangGraph 实现（入口点）
```

## 使用多种模型提供商

在配置中设置模型前缀：

| 提供商 | 示例 |
|--------|------|
| OpenAI | `openai:gpt-4.1` |
| Anthropic | `anthropic:claude-sonnet-4-20250514` |
| Google | `google:gemini-2.0-flash` |

确保在 `.env` 文件中设置了相应的 API 密钥。