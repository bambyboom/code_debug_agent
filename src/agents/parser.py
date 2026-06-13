"""
解析器代理 (Parser Agent)
========================
第一个智能体：识别并分析代码中的错误。
输出结构化错误分析 JSON。
"""

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from ..graph.state import DebugState
from ..llm.provider import LLMProvider

# ========== 解析器系统提示词 ==========
PARSER_SYSTEM_PROMPT = """你是一位资深代码审查专家，擅长识别各种编程语言中的错误和缺陷。

你的任务：
1. 仔细审查用户提供的代码
2. 识别所有潜在问题：语法错误、逻辑缺陷、运行时错误、安全漏洞、性能问题
3. 输出严格 JSON 格式的分析结果

## 输出 JSON 格式

```json
{
  "error_type": "语法错误 / 逻辑缺陷 / 运行时错误 / 安全漏洞 / 性能问题",
  "error_location": "具体的行号、函数名或代码段描述",
  "error_severity": "critical / high / medium / low",
  "error_analysis": "详细分析：为什么这是错误、可能导致什么后果、修复方向建议",
  "parser_confidence": 0.85
}
```

## 信心评分标准
- 0.95-1.0: 非常确定，错误显而易见
- 0.80-0.94: 较为确定，错误可能性高
- 0.60-0.79: 中等确定，需要进一步验证
- 0.40-0.59: 不太确定，可能是潜在风险
- 0.0-0.39: 推测性分析

## 要求
- 仅输出 JSON，不要包含任何其他文字
- 如果未发现明显错误，error_type 设为 "无" 并说明原因
- 对于多个错误，选择最严重的一个进行分析，并在 error_analysis 中提及其他问题
- 分析必须具体，引用代码中的实际行或变量名
"""


def _clean_json_output(text: str) -> str:
    """从 LLM 输出中提取纯 JSON 字符串。"""
    # 尝试匹配 ```json ... ``` 代码块
    json_match = re.search(r"```json\s*([\s\S]*?)\s*```", text)
    if json_match:
        return json_match.group(1).strip()

    # 尝试匹配 ``` ... ``` 代码块
    code_match = re.search(r"```\s*([\s\S]*?)\s*```", text)
    if code_match:
        return code_match.group(1).strip()

    # 尝试匹配 { ... } 最外层 JSON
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

    # 回退：尝试修复常见的 JSON 问题
    try:
        # 修复未转义的换行符
        fixed = cleaned.replace("\n", "\\n")
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    # 最终回退：返回原始文本作为分析
    return {
        "error_type": "解析异常",
        "error_location": "未知",
        "error_severity": "medium",
        "error_analysis": text[:1000],
        "parser_confidence": 0.5,
    }


async def parser_node(
    state: DebugState, config: RunnableConfig
) -> Dict[str, Any]:
    """解析器代理节点。

    分析用户输入的代码，识别错误并输出结构化分析。

    Args:
        state: 调试工作流当前状态
        config: LangGraph 运行配置（含 llm_provider, llm_model 等）

    Returns:
        包含解析结果的状态更新字典
    """
    provider = config.get("configurable", {}).get("llm_provider", "deepseek")
    model = config.get("configurable", {}).get("llm_model", "deepseek-chat")
    parser_temp = config.get("configurable", {}).get("parser_temperature", 0.3)

    llm = LLMProvider.create(provider, model, temperature=parser_temp)

    # 构建用户消息
    user_parts = [
        f"## 编程语言\n{state['language']}",
        f"\n## 原始代码\n```{state['language']}\n{state['original_code']}\n```",
    ]
    if state.get("error_description"):
        user_parts.append(f"\n## 用户错误描述\n{state['error_description']}")

    user_message = "\n".join(user_parts)

    messages = [
        SystemMessage(content=PARSER_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    response = await llm.ainvoke(messages)
    content = response.content if hasattr(response, "content") else str(response)

    # 解析 JSON 输出
    parsed = _parse_llm_json(content)

    # 构建日志
    timestamp = datetime.now(timezone.utc).isoformat()
    log_entry = {
        "agent": "parser",
        "reasoning": content,
        "confidence": parsed.get("parser_confidence", 0.5),
        "timestamp": timestamp,
        "iteration": state.get("iteration_count", 1),
    }

    return {
        "error_type": parsed.get("error_type", "未知"),
        "error_location": parsed.get("error_location", ""),
        "error_severity": parsed.get("error_severity", "medium"),
        "error_analysis": json.dumps(parsed, ensure_ascii=False, indent=2),
        "parser_confidence": parsed.get("parser_confidence", 0.5),
        "agent_logs": [log_entry],
        "status": "running",
    }
