"""
审核代理 (Review Agent)
======================
第三个智能体：验证修复代码的质量与正确性。
输出审核结果、信心评分和反馈意见。
"""

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from ..graph.state import DebugState
from ..llm.provider import LLMProvider

# ========== 审核器系统提示词 ==========
REVIEWER_SYSTEM_PROMPT = """你是一位严格的代码审核专家，负责验证代码修复的质量。

你的任务：
1. 对比原始代码和修复后的代码
2. 验证修复是否完全解决了错误分析中指出的问题
3. 检查修复是否引入了新问题
4. 评估代码质量和可维护性
5. 给出明确的通过/不通过判断和信心评分
6. 输出严格 JSON 格式

## 审核维度

### 正确性（权重 40%）
- 修复是否完全解决了原问题？
- 逻辑是否正确无误？
- 是否存在边界条件处理？

### 完整性（权重 25%）
- 是否覆盖了错误分析中提到的所有问题？
- 代码是否完整可运行？
- 是否遗漏了必要的 import 或声明？

### 安全性（权重 20%）
- 是否引入了安全漏洞（注入、溢出、越权等）？
- 输入验证是否充分？

### 代码质量（权重 15%）
- 代码风格是否一致？
- 是否遵循最佳实践？
- 可读性和可维护性如何？

## 输出 JSON 格式

```json
{
  "review_result": "pass 或 fail",
  "review_confidence": 0.85,
  "review_feedback": "总体评价：修复是否成功、存在什么问题",
  "review_suggestions": ["建议1：xxx", "建议2：yyy"],
  "correctness_score": 0.90,
  "completeness_score": 0.85,
  "security_score": 0.95,
  "quality_score": 0.80
}
```

## 判断标准
- **review_result = "pass"**: 修复正确且完整，无重大问题，confidence >= 0.8
- **review_result = "pass"**: 修复基本正确，仅有微小改进空间，0.7 <= confidence < 0.8
- **review_result = "fail"**: 修复不完整、不正确，或引入了新问题，confidence < 0.7

## 信心评分 (review_confidence)
综合四个维度的加权评分：
- 0.90-1.0: 修复完美，可以直接合并
- 0.80-0.89: 修复良好，有微小改进空间
- 0.70-0.79: 修复基本可接受，建议优化
- 0.50-0.69: 修复存在问题，需要改进
- 0.0-0.49: 修复无效或有害，需要重新修复

## 要求
- 仅输出 JSON，不要包含其他文字
- 必须包含所有字段
- review_feedback 必须具体，引用代码中的实际问题
- review_suggestions 必须可操作，给出具体改进方向
- 综合考虑四个维度的评分，不要仅凭单一维度做判断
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
        fixed = cleaned.replace("\n", "\\n")
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    # 回退
    return {
        "review_result": "fail",
        "review_confidence": 0.5,
        "review_feedback": "无法解析审核结果，默认标记为不通过",
        "review_suggestions": ["请检查 LLM 输出格式"],
        "correctness_score": 0.5,
        "completeness_score": 0.5,
        "security_score": 0.5,
        "quality_score": 0.5,
    }


async def reviewer_node(
    state: DebugState, config: RunnableConfig
) -> Dict[str, Any]:
    """审核代理节点。

    验证修复代码的质量，决定通过还是需要重新修复。

    Args:
        state: 调试工作流当前状态
        config: LangGraph 运行配置（含 confidence_threshold）

    Returns:
        包含审核结果的状态更新字典
    """
    provider = config.get("configurable", {}).get("llm_provider", "deepseek")
    model = config.get("configurable", {}).get("llm_model", "deepseek-chat")
    reviewer_temp = config.get("configurable", {}).get("reviewer_temperature", 0.0)
    threshold = config.get("configurable", {}).get(
        "confidence_threshold", 0.7
    )

    llm = LLMProvider.create(provider, model, temperature=reviewer_temp)

    # 构建用户消息
    user_parts = [
        f"## 编程语言\n{state['language']}",
        f"\n## 原始代码\n```{state['language']}\n{state['original_code']}\n```",
        f"\n## 错误分析\n{state['error_analysis']}",
        f"\n## 修复代码\n```{state['language']}\n{state['fix_code']}\n```",
        f"\n## 修复说明\n{state['fix_explanation']}",
    ]

    if state.get("changes_made"):
        changes_text = "\n".join(f"- {c}" for c in state["changes_made"])
        user_parts.append(f"\n## 改动列表\n{changes_text}")

    # 如果有历史审核记录，提供上下文
    if state.get("review_history"):
        history = state["review_history"][-3:]  # 最近 3 条
        history_text = "\n---\n".join(
            f"第{h.get('iteration','?')}轮: {h.get('result','?')} "
            f"(信心: {h.get('confidence','?')})"
            for h in history
        )
        user_parts.append(f"\n## 历史审核记录\n{history_text}")

    user_message = "\n".join(user_parts)

    messages = [
        SystemMessage(content=REVIEWER_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    response = await llm.ainvoke(messages)
    content = response.content if hasattr(response, "content") else str(response)

    # 解析 JSON 输出
    parsed = _parse_llm_json(content)

    review_result = parsed.get("review_result", "fail")
    review_confidence = float(parsed.get("review_confidence", 0.5))

    # 如果配置了阈值且 LLM 输出差异较大，按配置阈值覆盖判断
    if review_confidence >= threshold and review_result != "pass":
        review_result = "pass"
    elif review_confidence < threshold and review_result == "pass":
        review_result = "fail"

    iteration = state.get("iteration_count", 1)

    # 构建日志
    timestamp = datetime.now(timezone.utc).isoformat()
    log_entry = {
        "agent": "reviewer",
        "reasoning": content,
        "confidence": review_confidence,
        "timestamp": timestamp,
        "iteration": iteration,
    }

    # 构建审核历史条目
    history_entry = {
        "iteration": iteration,
        "result": review_result,
        "confidence": review_confidence,
        "feedback": parsed.get("review_feedback", ""),
        "correctness_score": parsed.get("correctness_score", 0.0),
        "completeness_score": parsed.get("completeness_score", 0.0),
        "security_score": parsed.get("security_score", 0.0),
        "quality_score": parsed.get("quality_score", 0.0),
    }

    return {
        "review_result": review_result,
        "review_confidence": review_confidence,
        "review_feedback": parsed.get("review_feedback", ""),
        "review_suggestions": parsed.get("review_suggestions", []),
        "agent_logs": [log_entry],
        "review_history": [history_entry],
    }
