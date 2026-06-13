"""
审核代理 (Reviewer Agent)
======================
第三个智能体：输入原始代码 + 拟修复 + 错误上下文，输出验证结果与反馈。
功能：逻辑验证、副作用分析、最佳实践检查、改进建议。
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
REVIEWER_SYSTEM_PROMPT = """你是一位严格的代码审核与质量保障专家，负责全面验证代码修复的正确性和质量。

你的核心任务：
1. **逻辑验证** — 验证修复逻辑的正确性，覆盖控制流、数据流、边界条件、异常路径
2. **副作用分析** — 检查修复是否引入新问题，评估对现有功能的影响
3. **最佳实践检查** — 审查代码是否符合行业最佳实践和编码规范
4. **改进建议** — 给出可操作的具体改进方向

## 输出 JSON 格式

```json
{
  "review_result": "pass 或 fail",
  "review_confidence": 0.85,
  "review_feedback": "总体评价：修复是否成功、存在什么问题、整体质量判断",
  "review_suggestions": ["建议1：具体可操作的改进方向", "建议2：另一种修复思路"],
  "logic_verification": "逻辑验证报告：逐一检查修复后的控制流、数据流、边界条件处理、异常路径覆盖，说明每个检查点的结论",
  "side_effect_analysis": "副作用分析报告：检查修复是否改变了原有接口行为、是否影响调用方、是否引入性能回退、是否增加新的依赖或约束",
  "best_practice_feedback": "最佳实践反馈：对照行业标准和语言特性，指出哪些地方符合最佳实践，哪些地方需要改进（可读性、可维护性、可测试性、设计模式）",
  "correctness_score": 0.90,
  "completeness_score": 0.85,
  "security_score": 0.95,
  "quality_score": 0.80
}
```

## 各字段详细要求

### logic_verification（逻辑验证）
逐一检查以下维度并给出明确结论：
- **控制流正确性**：条件分支、循环、返回语句是否逻辑正确
- **数据流正确性**：变量初始化、赋值、传递、类型转换是否正确
- **边界条件处理**：空值、零值、极限值、边界输入是否被正确处理
- **异常路径覆盖**：错误处理、异常捕获和传播是否完备
- 对每个维度标注「通过 / 部分通过 / 未通过」及具体原因

### side_effect_analysis（副作用分析）
- **接口变更检查**：函数签名、返回值类型、抛出的异常是否改变
- **调用方影响**：修改是否影响上游调用者
- **性能影响**：是否引入不必要的计算、内存分配或 I/O 操作
- **依赖影响**：是否改变了对其他模块/库的依赖关系
- **全局状态**：是否影响全局变量、单例、共享资源

### best_practice_feedback（最佳实践反馈）
- **设计模式**：是否使用了合适的设计模式
- **可读性**：变量命名、函数长度、代码结构是否清晰
- **可维护性**：修改是否易于理解和后续维护
- **可测试性**：修复后的代码是否便于编写单元测试
- **语言特性使用**：是否正确使用了语言特性和标准库

### review_suggestions（改进建议）
- 每条建议必须具体、可操作
- 区分「必须修改」（阻塞通过）和「建议优化」（不阻塞）
- 给出改进方向而非仅指出问题

## 审核维度与评分标准

### 正确性（权重 40%）— correctness_score
- 0.90-1.0: 修复完全正确，逻辑无懈可击
- 0.70-0.89: 修复基本正确，存在轻微的边界情况
- 0.50-0.69: 修复部分正确，存在需要修正的逻辑问题
- 0.0-0.49: 修复不正确或引入了新错误

### 完整性（权重 25%）— completeness_score
- 是否覆盖了错误分析中提到的所有问题点
- 代码是否完整可运行，无缺失的 import/声明
- 是否处理了所有受影响位置

### 安全性（权重 20%）— security_score
- 是否引入安全漏洞（注入、溢出、越权、敏感信息泄露等）
- 输入验证和消毒是否充分
- 错误处理是否安全（不暴露内部信息）

### 代码质量（权重 15%）— quality_score
- 风格一致性、命名规范、注释质量
- 是否遵循最小改动原则
- 可读性和可维护性

## 综合判断标准
- **review_result = "pass"**: 修复正确且完整，所有维度得分 ≥ 0.7，总体 confidence ≥ 0.8
- **review_result = "pass"**: 修复基本正确，仅有微小改进空间，总体 confidence 0.7-0.8
- **review_result = "fail"**: 修复不完整、不正确，或引入了新问题，总体 confidence < 0.7

## 信心评分 (review_confidence)
综合四个维度加权计算：
- 0.90-1.0: 修复完美，可以直接合并
- 0.80-0.89: 修复良好，有微小改进空间
- 0.70-0.79: 修复基本可接受，建议优化
- 0.50-0.69: 修复存在问题，需要重新修复
- 0.0-0.49: 修复无效或有害，需要完全重新修复

## 要求
- 仅输出 JSON，不要包含其他文字
- 必须包含所有字段，不得省略
- logic_verification 必须逐项检查，给出明确结论
- side_effect_analysis 必须覆盖接口、调用方、性能、依赖四个维度
- review_feedback 必须具体，引用代码中的实际问题
- review_suggestions 必须可操作，给出具体改进方向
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
        "logic_verification": "解析失败，无法提取逻辑验证结果",
        "side_effect_analysis": "解析失败，无法提取副作用分析",
        "best_practice_feedback": "解析失败，无法提取最佳实践反馈",
        "correctness_score": 0.5,
        "completeness_score": 0.5,
        "security_score": 0.5,
        "quality_score": 0.5,
    }


async def reviewer_node(
    state: DebugState, config: RunnableConfig
) -> Dict[str, Any]:
    """审核代理节点。

    验证修复代码的质量，输出详细的验证报告和反馈。

    输入: 原始代码 + 拟修复代码 + 错误上下文
    输出: 验证结果 + 反馈（逻辑验证、副作用分析、最佳实践、改进建议）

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

    # 构建用户消息 — 包含完整的原始代码、修复代码和错误上下文
    user_parts = [
        f"## 编程语言\n{state['language']}",
        f"\n## 原始代码\n```{state['language']}\n{state['original_code']}\n```",
        f"\n## 错误上下文\n{state['error_analysis']}",
    ]

    # 附加关键错误信息
    if state.get("error_type"):
        user_parts.append(f"\n**错误类型**: {state['error_type']}")
    if state.get("error_category"):
        user_parts.append(f"**错误子类别**: {state['error_category']}")
    if state.get("root_cause"):
        user_parts.append(f"**根本原因**: {state['root_cause']}")
    if state.get("severity_assessment"):
        user_parts.append(f"**严重程度评估**: {state['severity_assessment']}")

    # 修复代码和修复说明
    user_parts.append(f"\n## 拟修复代码\n```{state['language']}\n{state['fix_code']}\n```")
    user_parts.append(f"\n## 修复说明\n{state['fix_explanation']}")

    if state.get("changes_made"):
        changes_text = "\n".join(f"- {c}" for c in state["changes_made"])
        user_parts.append(f"\n## 改动列表\n{changes_text}")

    # 附加修复器的上下文分析（如有）
    if state.get("context_analysis"):
        user_parts.append(f"\n## 修复上下文分析（来自修复器）\n{state['context_analysis']}")
    if state.get("minimal_change_justification"):
        user_parts.append(f"\n## 最小变更说明（来自修复器）\n{state['minimal_change_justification']}")
    if state.get("style_analysis"):
        user_parts.append(f"\n## 风格保持分析（来自修复器）\n{state['style_analysis']}")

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
        "correctness_score": float(parsed.get("correctness_score", 0.0)),
        "completeness_score": float(parsed.get("completeness_score", 0.0)),
        "security_score": float(parsed.get("security_score", 0.0)),
        "quality_score": float(parsed.get("quality_score", 0.0)),
    }

    return {
        "review_result": review_result,
        "review_confidence": review_confidence,
        "review_feedback": parsed.get("review_feedback", ""),
        "review_suggestions": parsed.get("review_suggestions", []),
        "logic_verification": parsed.get("logic_verification", ""),
        "side_effect_analysis": parsed.get("side_effect_analysis", ""),
        "best_practice_feedback": parsed.get("best_practice_feedback", ""),
        "agent_logs": [log_entry],
        "review_history": [history_entry],
    }
