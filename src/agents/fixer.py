"""
修复代理 (Fix Agent)
===================
第二个智能体：根据解析器分析生成修复代码。
支持接收审核反馈进行多轮修复。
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
FIXER_SYSTEM_PROMPT = """你是一位资深软件工程师，擅长快速准确地修复代码缺陷。

你的任务：
1. 根据错误分析，生成修复后的完整代码
2. 解释修复思路和具体改动
3. 评估修复方案的可靠性
4. 如果提供了审核反馈，必须针对反馈中指出的问题进行修正
5. 输出严格 JSON 格式

## 输出 JSON 格式

```json
{
  "fix_code": "修复后的完整代码（保持原有缩进和风格）",
  "fix_explanation": "修复说明：修改了什么、为什么这样改",
  "changes_made": ["改动1：在xx行修改了yy", "改动2：在xx行增加了zz"],
  "fixer_confidence": 0.90
}
```

## 修复原则
- **最小改动原则**：只修改有问题的部分，保持代码整体结构不变
- **保持风格一致**：遵循原代码的命名、缩进、注释风格
- **预防新问题**：修复不能引入新的 bug
- **完整性**：输出完整的可运行代码，不仅仅是 diff
- **审核反馈优先**：如果存在审核反馈，必须针对反馈中列出的问题逐一修正

## 信心评分
- 0.95+: 修复方案经过验证，确保正确
- 0.85-0.94: 修复方案逻辑正确，覆盖所有已知问题
- 0.70-0.84: 修复方案基本正确，可能有边缘情况未覆盖
- 0.50-0.69: 修复方案是推测性的

## 要求
- 仅输出 JSON，不要包含其他解释文字
- fix_code 中的代码必须可直接运行
- changes_made 必须具体，说明改动的文件和行号/位置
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
        "fix_code": text[:3000],
        "fix_explanation": "无法解析结构化输出，请检查 LLM 响应",
        "changes_made": [],
        "fixer_confidence": 0.5,
    }


async def fixer_node(
    state: DebugState, config: RunnableConfig
) -> Dict[str, Any]:
    """修复代理节点。

    根据错误分析和（可选的）审核反馈，生成修复代码。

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

    # 构建用户消息
    user_parts = [
        f"## 编程语言\n{state['language']}",
        f"\n## 原始代码\n```{state['language']}\n{state['original_code']}\n```",
        f"\n## 错误分析\n{state['error_analysis']}",
    ]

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
        user_parts.append(f"\n## 上一轮修复代码\n```{state['language']}\n{state.get('fix_code', '')}\n```")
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
        "fixer_confidence": parsed.get("fixer_confidence", 0.7),
        "agent_logs": [log_entry],
    }
