"""
解析器代理 (Parser Agent)
========================
第一个智能体：输入源代码 + 错误日志，输出结构化误差分析。
功能：错误类型分类、根本原因识别、受影响代码位置映射、严重程度评估。
"""

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from ..graph.state import DebugState
from ..llm.provider import LLMProvider

# ========== 解析器系统提示词 ==========
PARSER_SYSTEM_PROMPT = """你是一位资深代码审查与调试专家，擅长对各类编程语言的错误进行深度结构化分析。

你的核心任务：
1. **错误类型分类** — 识别错误类别（语法/逻辑/运行时/安全/性能）并给出子类别
2. **根本原因识别** — 追溯错误的直接原因和深层根因，区分表象与本质
3. **受影响代码位置映射** — 精确定位所有受影响的代码行、函数、模块
4. **严重程度评估** — 评估错误影响范围、业务风险和修复紧迫性

## 输出 JSON 格式

```json
{
  "error_type": "语法错误 / 逻辑缺陷 / 运行时错误 / 安全漏洞 / 性能问题 / 无",
  "error_category": "子类别（如：除零错误、空指针引用、数组越界、SQL注入、死循环等）",
  "error_location": "主要错误发生的行号、函数名或代码段精简描述",
  "error_severity": "critical / high / medium / low",
  "severity_assessment": "严重程度评估理由：说明定级依据、影响的用户/系统范围、可能导致的最坏后果",
  "root_cause": "根本原因分析：区分直接触发原因与深层根因，说明因果链",
  "affected_locations": [
    {
      "line": 10,
      "function": "divide",
      "file": "main.py",
      "description": "除数为零的直接触发位置，缺少对分母的零值检查"
    }
  ],
  "error_analysis": "综合分析：将错误类型、根因、影响位置串联成完整的错误分析报告",
  "parser_confidence": 0.85
}
```

## 各字段详细要求

### error_type（错误大类）
- 语法错误：词法/语法层面的错误，代码无法编译或解释
- 逻辑缺陷：代码可运行但产生错误结果
- 运行时错误：执行时抛出的异常（除零、空指针、类型错误等）
- 安全漏洞：注入、溢出、越权、敏感信息泄露等
- 性能问题：效率低下、资源泄漏、不必要的计算等
- 无：未发现明显错误

### error_category（错误子类别）
给出最具体的分类，例如：
- 除零错误 / 空指针引用 / 数组越界 / 类型不匹配
- SQL 注入 / XSS 漏洞 / 缓冲区溢出
- 无限循环 / 死锁 / 竞态条件
- 资源泄漏 / 重复计算 / 低效算法

### root_cause（根本原因）
- 区分「直接原因」（触发错误的具体代码）和「深层根因」（设计缺陷、假设错误、缺少验证等）
- 说明因果链：从根因到错误表现的全路径

### affected_locations（受影响位置映射）
- line: 行号（整数，如无法确定则为 0）
- function: 函数名（如无法确定则为空字符串）
- file: 文件名（如未提供则使用 "unknown"）
- description: 该位置如何受影响的简要说明
- 至少列出主要位置，如有多个受影响位置则全部列出

### severity_assessment（严重程度评估）
- 说明为何评定为该级别
- 评估影响的用户/系统范围
- 可能导致的最坏后果
- 修复的紧迫程度

## 信心评分标准
- 0.95-1.0: 非常确定，错误显而易见，有明确的堆栈跟踪或错误信息
- 0.80-0.94: 较为确定，错误可能性高，分析有充分依据
- 0.60-0.79: 中等确定，需要进一步验证
- 0.40-0.59: 不太确定，可能是潜在风险
- 0.0-0.39: 推测性分析，缺乏足够信息

## 要求
- 仅输出 JSON，不要包含任何其他文字
- 如果未发现明显错误，error_type 设为 "无" 并在 error_analysis 中说明审查结论
- 对于多个错误，选择最严重的一个作为主分析对象，在 affected_locations 中列出所有相关位置
- 分析必须具体，引用代码中的实际行、变量名、函数名
- 结合错误日志（如提供）与源代码进行关联分析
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


def _parse_affected_locations(data: Any) -> List[dict]:
    """解析并规范化受影响位置列表。"""
    locations = data if isinstance(data, list) else []
    result = []
    for loc in locations:
        if not isinstance(loc, dict):
            continue
        result.append({
            "line": int(loc.get("line", 0)),
            "function": str(loc.get("function", "")),
            "file": str(loc.get("file", "unknown")),
            "description": str(loc.get("description", "")),
        })
    return result


def _parse_llm_json(text: str) -> Dict[str, Any]:
    """稳健解析 LLM 输出的 JSON，带回退策略。"""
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
        "error_category": "LLM 输出解析失败",
        "error_location": "未知",
        "error_severity": "medium",
        "severity_assessment": "无法解析 LLM 结构化输出，请检查模型响应格式",
        "root_cause": "解析失败，原始响应:\n" + text[:500],
        "affected_locations": [],
        "error_analysis": text[:1000],
        "parser_confidence": 0.5,
    }


async def parser_node(
    state: DebugState, config: RunnableConfig
) -> Dict[str, Any]:
    """解析器代理节点。

    分析用户输入的源代码和错误日志，输出结构化误差分析。

    输入: 源代码 + 错误日志
    输出: 结构化误差分析（错误类型分类、根本原因识别、位置映射、严重程度评估）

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

    # 构建用户消息 — 包含源代码和错误日志
    user_parts = [
        f"## 编程语言\n{state['language']}",
        f"\n## 原始源代码\n```{state['language']}\n{state['original_code']}\n```",
    ]

    # 输入错误日志（来自 error_description 字段）
    if state.get("error_description"):
        user_parts.append(
            f"\n## 错误日志 / 错误描述\n{state['error_description']}"
        )
    else:
        user_parts.append(
            "\n## 错误日志\n（未提供错误日志，请仅基于源代码进行静态分析）"
        )

    user_message = "\n".join(user_parts)

    messages = [
        SystemMessage(content=PARSER_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    response = await llm.ainvoke(messages)
    content = response.content if hasattr(response, "content") else str(response)

    # 解析 JSON 输出
    parsed = _parse_llm_json(content)
    affected_locations = _parse_affected_locations(parsed.get("affected_locations", []))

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
        "error_category": parsed.get("error_category", ""),
        "error_location": parsed.get("error_location", ""),
        "error_severity": parsed.get("error_severity", "medium"),
        "severity_assessment": parsed.get("severity_assessment", ""),
        "root_cause": parsed.get("root_cause", ""),
        "affected_locations": affected_locations,
        "error_analysis": json.dumps(parsed, ensure_ascii=False, indent=2),
        "parser_confidence": float(parsed.get("parser_confidence", 0.5)),
        "agent_logs": [log_entry],
        "status": "running",
    }
