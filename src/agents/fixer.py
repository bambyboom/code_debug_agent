"""
修复代理 (Fixer Agent)
===================
第二个智能体：输入错误分析 + 原始代码，输出拟议代码修复。
功能：上下文感知代码生成、最小变更优化、风格保存、信心评分。
"""

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from ..graph.state import DebugState
from ..llm.provider import LLMProvider

# ========== 修复器系统提示词 ==========
FIXER_SYSTEM_PROMPT = """你是一位资深软件工程师，擅长在充分理解上下文后进行精准、最小化的代码修复。

你的核心任务：
1. **上下文感知代码生成** — 理解代码的完整上下文（调用链、依赖、数据流）后生成修复
2. **最小变更优化** — 仅修改必要的部分，不做无关重构或风格调整
3. **风格保存** — 严格保持原代码的命名规范、缩进、注释风格和代码结构
4. **信心评分** — 对修复方案给出客观的信心评估

## 输出 JSON 格式

```json
{
  "fix_code": "修复后的完整代码（保持原有缩进和风格，可直接运行）",
  "fix_explanation": "修复说明：修改了什么、为什么这样改、修复逻辑",
  "changes_made": ["改动1：在第X行修改了Y为Z，原因：...", "改动2：在第X行增加了Z，原因：..."],
  "context_analysis": "上下文感知分析：说明在生成修复时考虑了哪些上下文因素（调用者、被调用者、变量作用域、异常传播路径等），以及这些上下文如何影响修复决策",
  "minimal_change_justification": "最小变更优化说明：解释为何这些修改是解决问题所需的最小变更，为何未修改其他看似相关但实际无关的代码，以及如何避免过度工程化",
  "style_analysis": "风格保持分析：说明修复代码如何在以下方面与原代码保持一致——命名规范（变量/函数/类名）、缩进与空格、注释风格、代码组织方式、语言特性使用习惯",
  "fixer_confidence": 0.90
}
```

## 各字段详细要求

### context_analysis（上下文感知分析）
- 分析了哪些上下文：调用链上下游、变量作用域、异常处理链路、类型约束等
- 上下文如何影响修复决策：为何选择这种修复方式而非其他方案
- 对潜在间接影响的评估

### minimal_change_justification（最小变更优化）
- 逐条说明每个改动为何必要且充分
- 说明哪些看似相关的问题实际不需要修改，以及判断依据
- 避免过度工程化的边界判断

### style_analysis（风格保持分析）
- 命名规范：变量/函数/类名的大小写、前缀、缩写风格
- 缩进与空格：空格 vs Tab、缩进宽度、空行习惯
- 注释风格：行注释 vs 块注释、注释语言、文档字符串格式
- 代码组织：import 顺序、函数排序、类结构
- 语言特性：是否使用类型注解、lambda、列表推导式等

### changes_made（改动列表）
每条改动必须包含：
- 改动的具体位置（行号或函数名）
- 改了什么
- 为什么这样改

## 修复原则
- **最小改动原则**：只修改有问题的部分，保持代码整体结构不变
- **保持风格一致**：遵循原代码的命名、缩进、注释风格，不做风格重构
- **预防新问题**：修复不能引入新的 bug，考虑边界条件
- **完整性**：输出完整的可运行代码，不仅仅是 diff 片段
- **审核反馈优先**：如果存在审核反馈，必须针对反馈中列出的问题逐一修正

## 信心评分
- 0.95-1.0: 修复方案经过充分验证，覆盖所有边界情况
- 0.85-0.94: 修复方案逻辑正确，覆盖所有已知问题
- 0.70-0.84: 修复方案基本正确，可能有边缘情况未覆盖
- 0.50-0.69: 修复方案是推测性的，需要进一步审查

## 要求
- 仅输出 JSON，不要包含其他解释文字
- fix_code 中的代码必须完整且可直接运行
- changes_made 必须具体，每条说明改动位置、内容和原因
- 当有审核反馈时，在 fix_explanation 中逐条说明如何处理每条反馈
"""


def _clean_json_output(text: str) -> str:
    """从 LLM 输出中提取纯 JSON 字符串。"""
    json_match = re.search(r"```json\s*([\s\S]*?)\s*```", text)
    if json_match:
        return json_match.group(1).strip()

    code_match = re.search(r"```\s*([\s\S]*?)\s*```", text)
    if code_match:
        return code_match.group(1).strip()

    brace_match = re.search(r"\{[\s\S]*\}", text)
    if brace_match:
        return brace_match.group(0).strip()

    return text.strip()


def _parse_llm_json(text: str) -> Dict[str, Any]:
    """稳健解析 LLM 输出的 JSON。"""
    cleaned = _clean_json_output(text)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    try:
        fixed = cleaned.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    # 回退：将整个响应作为修复代码
    return {
        "fix_code": text[:5000],
        "fix_explanation": "无法解析结构化输出，请检查 LLM 响应格式",
        "changes_made": [],
        "context_analysis": "解析失败，无法提取上下文分析",
        "minimal_change_justification": "解析失败，无法提取最小变更说明",
        "style_analysis": "解析失败，无法提取风格分析",
        "fixer_confidence": 0.5,
    }


async def fixer_node(
    state: DebugState, config: RunnableConfig
) -> Dict[str, Any]:
    """修复代理节点。

    根据错误分析和（可选的）审核反馈，生成修复代码。

    输入: 错误分析 + 原始代码
    输出: 拟议代码修复（上下文感知、最小变更、风格保持、信心评分）

    Args:
        state: 调试工作流当前状态
        config: LangGraph 运行配置

    Returns:
        包含修复结果的状态更新字典
    """
    provider = config.get("configurable", {}).get("llm_provider", "deepseek")
    model = config.get("configurable", {}).get("llm_model", "deepseek-chat")
    fixer_temp = config.get("configurable", {}).get("fixer_temperature", 0.3)

    llm = LLMProvider.create(provider, model, temperature=fixer_temp)

    # 构建用户消息 — 包含完整的错误分析上下文
    user_parts = [
        f"## 编程语言\n{state['language']}",
        f"\n## 原始代码\n```{state['language']}\n{state['original_code']}\n```",
        f"\n## 错误分析报告\n{state['error_analysis']}",
    ]

    # 附加解析器的关键结构化字段，帮助修复器更好理解错误
    if state.get("error_type"):
        user_parts.append(f"\n## 错误类型\n{state['error_type']}")
    if state.get("error_category"):
        user_parts.append(f"\n## 错误子类别\n{state['error_category']}")
    if state.get("root_cause"):
        user_parts.append(f"\n## 根本原因\n{state['root_cause']}")
    if state.get("severity_assessment"):
        user_parts.append(f"\n## 严重程度评估\n{state['severity_assessment']}")
    if state.get("affected_locations"):
        loc_text = "\n".join(
            f"- 行{loc.get('line', '?')} `{loc.get('function', '?')}`: {loc.get('description', '')}"
            for loc in state["affected_locations"]
        )
        user_parts.append(f"\n## 受影响位置\n{loc_text}")

    # 如果有审核反馈（多轮修复场景），加入反馈信息
    review_feedback = state.get("review_feedback", "")
    review_suggestions = state.get("review_suggestions", [])
    iteration = state.get("iteration_count", 1)

    if review_feedback and iteration > 1:
        user_parts.append(f"\n## ⚠️ 上一轮审核反馈（第 {iteration - 1} 轮）")
        user_parts.append(f"\n**审核结论**: {review_feedback}")
        if review_suggestions:
            suggestions_text = "\n".join(
                f"- {s}" for s in review_suggestions[-5:]  # 只取最近5条
            )
            user_parts.append(f"\n**改进建议**:\n{suggestions_text}")
        user_parts.append(
            f"\n## 上一轮修复代码\n```{state['language']}\n{state.get('fix_code', '')}\n```"
        )
        user_parts.append(
            "\n请针对审核反馈中的每一条意见进行修正，确保本次修复完全解决问题。"
        )

    user_message = "\n".join(user_parts)

    messages = [
        SystemMessage(content=FIXER_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    response = await llm.ainvoke(messages)
    content = response.content if hasattr(response, "content") else str(response)

    # 解析 JSON 输出
    parsed = _parse_llm_json(content)

    # 构建日志
    timestamp = datetime.now(timezone.utc).isoformat()
    log_entry = {
        "agent": "fixer",
        "reasoning": content,
        "confidence": parsed.get("fixer_confidence", 0.7),
        "timestamp": timestamp,
        "iteration": iteration,
    }

    return {
        "fix_code": parsed.get("fix_code", ""),
        "fix_explanation": parsed.get("fix_explanation", ""),
        "changes_made": parsed.get("changes_made", []),
        "context_analysis": parsed.get("context_analysis", ""),
        "minimal_change_justification": parsed.get("minimal_change_justification", ""),
        "style_analysis": parsed.get("style_analysis", ""),
        "fixer_confidence": float(parsed.get("fixer_confidence", 0.7)),
        "agent_logs": [log_entry],
    }
