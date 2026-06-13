# 🐛 三智能体自主代码调试工具

基于 **LangGraph** 的多智能体循环代码调试系统，通过「解析器代理 → 修复代理 → 审核代理」循环迭代，自动发现并修复代码错误。

---

## 📐 架构概览

```
┌─────────────────────────────────────────────────────────┐
│                      START                              │
│                        │                                │
│                        ▼                                │
│              ┌──────────────────┐                       │
│              │  🔍 解析器代理    │  识别错误类型、       │
│              │  Parser Agent    │  位置、严重程度       │
│              └────────┬─────────┘                       │
│                       │                                 │
│                       ▼                                 │
│              ┌──────────────────┐                       │
│      ┌──────│  🔧 修复代理    │   生成修复代码          │
│      │       │  Fixer Agent    │                        │
│      │       └────────┬─────────┘                       │
│      │                │                                 │
│      │                ▼                                 │
│      │       ┌──────────────────┐                       │
│      │       │  ✅ 审核代理    │   验证修复质量         │
│      │       │  Reviewer Agent │   四维评分             │
│      │       └────────┬─────────┘                       │
│      │                │                                 │
│      │      ┌─────────┴─────────┐                       │
│      │      │                   │                       │
│      │      ▼                   ▼                       │
│      │  (未通过)            (通过/达上限)                │
│      │      │                   │                       │
│      │      │ 携带反馈          ▼                       │
│      └──────┘              ┌──────────┐                 │
│                            │   END    │                 │
│                            └──────────┘                 │
└─────────────────────────────────────────────────────────┘
```

### 三个智能体

| 智能体 | 角色 | 输入 | 输出 |
|--------|------|------|------|
| 🔍 **解析器代理** | 代码审查专家 | 原始代码 + 语言 + 错误描述 | 错误类型、位置、严重程度、详细分析 |
| 🔧 **修复代理** | 软件工程师 | 原始代码 + 错误分析 + 审核反馈 | 修复后的完整代码、修复说明、改动列表 |
| ✅ **审核代理** | 代码审核专家 | 原始代码 + 修复代码 + 错误分析 | 通过/不通过、信心评分、四维评分、反馈 |

### 审核四维评分体系

| 维度 | 权重 | 说明 |
|------|------|------|
| **正确性** | 40% | 修复是否完全解决原问题，逻辑是否正确 |
| **完整性** | 25% | 是否覆盖所有问题，代码是否完整可运行 |
| **安全性** | 20% | 是否引入安全漏洞，输入验证是否充分 |
| **代码质量** | 15% | 风格一致性、最佳实践、可维护性 |

---

## 🚀 快速开始

### 环境要求

- Python 3.10+
- 至少一个 LLM API Key（DeepSeek / OpenAI / Anthropic）

### 1. 克隆并安装

```bash
cd code_debug_agent
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
# DeepSeek（推荐，性价比高）
export DEEPSEEK_API_KEY="your-deepseek-api-key"

# 或 OpenAI
export OPENAI_API_KEY="your-openai-api-key"

# 或 Anthropic Claude
export ANTHROPIC_API_KEY="your-anthropic-api-key"
```

也可以创建 `.env` 文件：

```bash
# .env
DEEPSEEK_API_KEY=sk-xxxxx
OPENAI_API_KEY=sk-xxxxx
ANTHROPIC_API_KEY=sk-ant-xxxxx
```

### 3. 启动 Streamlit 界面

```bash
streamlit run src/ui/app.py
```

浏览器访问 `http://localhost:8501` 即可使用。

---

## 🐳 Docker 部署

### 使用 docker-compose（推荐）

```bash
# 构建并启动
DEEPSEEK_API_KEY=sk-xxxxx docker-compose up -d

# 查看日志
docker-compose logs -f

# 停止
docker-compose down
```

### 使用 Docker

```bash
# 构建镜像
docker build -t code-debug-agent .

# 运行容器
docker run -d \
  -p 8501:8501 \
  -e DEEPSEEK_API_KEY=sk-xxxxx \
  --name debug-agent \
  code-debug-agent
```

---

## 📁 项目结构

```
code_debug_agent/
├── README.md                     # 本文件
├── requirements.txt              # Python 依赖
├── Dockerfile                    # Docker 镜像构建文件
├── docker-compose.yml            # Docker Compose 编排
├── config/
│   └── config.yaml               # 项目配置文件
└── src/
    ├── __init__.py                # 包入口
    ├── llm/
    │   ├── __init__.py
    │   └── provider.py           # LLM 工厂类（OpenAI/DeepSeek/Anthropic）
    ├── graph/
    │   ├── __init__.py
    │   ├── state.py              # DebugState 状态定义（TypedDict）
    │   └── workflow.py           # LangGraph 图构建 + 条件路由 + 运行入口
    ├── agents/
    │   ├── __init__.py
    │   ├── parser.py             # 解析器代理（错误识别与分析）
    │   ├── fixer.py              # 修复代理（生成修复代码）
    │   └── reviewer.py           # 审核代理（验证修复质量）
    └── ui/
        ├── __init__.py
        └── app.py                # Streamlit Web 交互界面
```

### 核心模块说明

#### `src/graph/state.py` — 状态定义
定义了 `DebugState` TypedDict，包含 24 个字段，分为：
- **输入类**: `original_code`, `language`, `error_description`
- **解析器输出**: `error_type`, `error_location`, `error_severity`, `error_analysis`, `parser_confidence`
- **修复器输出**: `fix_code`, `fix_explanation`, `changes_made`, `fixer_confidence`
- **审核器输出**: `review_result`, `review_confidence`, `review_feedback`, `review_suggestions`
- **图控制**: `iteration_count`, `max_iterations`, `confidence_threshold`, `status`
- **日志**: `agent_logs`, `review_history`, `diff_output`

#### `src/graph/workflow.py` — 工作流引擎
- `build_debug_graph()` — 构建 LangGraph 状态图
- `decide_next()` — 条件路由函数
- `run_debug_session()` — 对外的便捷调用接口

#### `src/llm/provider.py` — LLM 工厂
支持三种 LLM 提供商：
- **DeepSeek**: 通过 OpenAI 兼容接口（base_url=https://api.deepseek.com）
- **OpenAI**: 标准 OpenAI API
- **Anthropic**: Claude 系列模型

#### `src/agents/` — 三个智能体
每个智能体接收当前 `DebugState` 和 `RunnableConfig`，返回状态更新字典。节点函数均为 `async`，支持 LangGraph 的流式执行。

#### `src/ui/app.py` — Streamlit 界面
完整的 Web 交互界面，支持：
- 侧边栏配置（LLM 选择、参数调节）
- 代码输入与错误描述
- 迭代过程实时展示
- 代理输出详情（推理内容 + 信心评分）
- 代码 Diff / 并排对比
- 调试历史记录

---

## 🎛️ 配置说明

编辑 `config/config.yaml` 可修改默认配置：

```yaml
llm:
  default_provider: deepseek      # 默认 LLM 提供商
  default_model: deepseek-chat    # 默认模型

graph:
  max_iterations: 3               # 最大迭代次数
  confidence_threshold: 0.7       # 审核通过信心阈值

agents:
  parser:
    temperature: 0.3              # 解析器温度
  fixer:
    temperature: 0.3              # 修复器温度
  reviewer:
    temperature: 0.0              # 审核器温度（建议为 0）
```

---

## 📊 使用流程

1. **配置**：在侧边栏选择 LLM 提供商、模型和参数
2. **输入代码**：在左侧文本区粘贴需要调试的代码
3. **描述错误**（可选）：在右侧描述遇到的问题
4. **开始调试**：点击「🚀 开始智能调试」按钮
5. **观察过程**：查看每轮迭代中三个代理的推理详情和信心评分
6. **获取结果**：查看代码 Diff 对比，下载修复后的代码

---

## 🔧 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| **图引擎** | LangGraph | 状态图构建、条件路由、检查点 |
| **LLM 集成** | LangChain | ChatOpenAI / ChatAnthropic 统一接口 |
| **Web 界面** | Streamlit | 交互式 UI，会话状态管理 |
| **配置** | PyYAML | YAML 配置文件解析 |
| **容器化** | Docker | 镜像构建与多环境部署 |

---

## 📝 开发计划

- [ ] 支持多文件项目调试
- [ ] 增加单元测试自动生成
- [ ] 接入代码执行沙箱（实际运行验证）
- [ ] 支持更多 LLM 提供商（Gemini、Qwen 等）
- [ ] 导出调试报告 PDF

---

## 📄 License

MIT License
