"""
LangGraph 调试工作流
===================
构建三智能体循环调试图，管理状态转换与条件路由。
"""

import difflib
from typing import Literal, Dict, Any, Optional

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .state import DebugState
from ..agents.parser import parser_node
from ..agents.fixer import fixer_node
from ..agents.reviewer import reviewer_node


def _generate_diff(original: str, fixed: str, language: str) -> str:
    """生成原始代码和修复代码的统一 diff 格式对比。

    Args:
        original: 原始代码
        fixed: 修复后代码
        language: 编程语言

    Returns:
        统一 diff 格式的字符串
    """
    diff_lines = list(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            fixed.splitlines(keepends=True),
            fromfile=f"原始代码.{language}",
            tofile=f"修复代码.{language}",
            lineterm="",
        )
    )
    return "\n".join(diff_lines) if diff_lines else "无差异"


def decide_next(state: DebugState) -> Literal["fixer", "end"]:
    """条件路由：决定审核后是否继续循环。

    路由逻辑：
    1. 审核通过 → END
    2. 达到最大迭代次数 → END（标记状态）
    3. 审核未通过且未达上限 → 返回 fixer_node 重新修复

    Args:
        state: 当前状态

    Returns:
        "fixer" 继续循环，或 "end" 终止
    """
    review_result = state.get("review_result", "fail")
    iteration_count = state.get("iteration_count", 1)
    max_iterations = state.get("max_iterations", 3)

    if review_result == "pass":
        return "end"

    if iteration_count >= max_iterations:
        return "end"

    return "fixer"


def build_debug_graph() -> StateGraph:
    """构建三智能体调试工作流图。

    图拓扑：
        START → parser → fixer → reviewer → [条件路由]
                                       ├── pass/iter_max → END
                                       └── fail → fixer (循环)

    Returns:
        编译后的 StateGraph 实例（使用 MemorySaver 检查点）
    """
    # 创建状态图
    workflow = StateGraph(DebugState)

    # 添加节点
    workflow.add_node("parser", parser_node)
    workflow.add_node("fixer", fixer_node)
    workflow.add_node("reviewer", reviewer_node)

    # 设置入口点
    workflow.set_entry_point("parser")

    # 添加边：parser → fixer
    workflow.add_edge("parser", "fixer")

    # 添加边：fixer → reviewer
    workflow.add_edge("fixer", "reviewer")

    # 添加条件边：reviewer → fixer（循环）或 END（终止）
    workflow.add_conditional_edges(
        "reviewer",
        decide_next,
        {
            "fixer": "fixer",
            "end": END,
        },
    )

    # 使用内存检查点（适合 Streamlit 会话管理）
    memory = MemorySaver()

    return workflow.compile(checkpointer=memory)


async def run_debug_session(
    original_code: str,
    language: str = "python",
    error_description: Optional[str] = None,
    llm_provider: str = "deepseek",
    llm_model: str = "deepseek-chat",
    max_iterations: int = 3,
    confidence_threshold: float = 0.7,
    parser_temperature: float = 0.3,
    fixer_temperature: float = 0.3,
    reviewer_temperature: float = 0.0,
    thread_id: str = "default",
) -> Dict[str, Any]:
    """运行一次完整的调试会话。

    这是对外提供的便捷函数，封装了图的构建和执行。

    Args:
        original_code: 待调试的原始代码
        language: 编程语言
        error_description: 用户对错误的描述（可选）
        llm_provider: LLM 提供商 ('openai', 'deepseek', 'anthropic')
        llm_model: 模型名称
        max_iterations: 最大迭代次数
        confidence_threshold: 审核通过的最小信心阈值
        parser_temperature: 解析器温度
        fixer_temperature: 修复器温度
        reviewer_temperature: 审核器温度
        thread_id: 会话线程 ID（用于检查点隔离）

    Returns:
        包含最终状态和所有日志的字典:
        {
            "final_state": {...},
            "diff": "...",
            "iterations": 3,
            "status": "passed"
        }
    """
    graph = build_debug_graph()

    # 构建初始状态
    initial_state = {
        "original_code": original_code,
        "language": language,
        "error_description": error_description or "",
        # 解析器输出
        "error_type": "",
        "error_category": "",
        "error_location": "",
        "error_severity": "",
        "severity_assessment": "",
        "root_cause": "",
        "affected_locations": [],
        "error_analysis": "",
        "parser_confidence": 0.0,
        # 修复器输出
        "fix_code": original_code,
        "fix_explanation": "",
        "changes_made": [],
        "context_analysis": "",
        "minimal_change_justification": "",
        "style_analysis": "",
        "fixer_confidence": 0.0,
        # 审核器输出
        "review_result": "fail",
        "review_confidence": 0.0,
        "review_feedback": "",
        "review_suggestions": [],
        "logic_verification": "",
        "side_effect_analysis": "",
        "best_practice_feedback": "",
        # 图控制
        "iteration_count": 1,
        "max_iterations": max_iterations,
        "confidence_threshold": confidence_threshold,
        "status": "running",
        # 日志
        "agent_logs": [],
        "review_history": [],
        "diff_output": None,
    }

    config = {
        "configurable": {
            "thread_id": thread_id,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "max_iterations": max_iterations,
            "confidence_threshold": confidence_threshold,
            "parser_temperature": parser_temperature,
            "fixer_temperature": fixer_temperature,
            "reviewer_temperature": reviewer_temperature,
        }
    }

    # 运行图
    final = None
    iteration_count = 0

    async for event in graph.astream(initial_state, config):
        # event 格式: {node_name: state_update_dict}
        for node_name, state_update in event.items():
            if node_name == "reviewer":
                iteration_count += 1

    # 获取最终状态
    snapshot = graph.get_state(config)
    if snapshot and snapshot.values:
        final_state = dict(snapshot.values)
    else:
        final_state = initial_state
        final_state["status"] = "error"

    # 确保状态正确
    final_state["iteration_count"] = iteration_count

    # 生成 diff
    fixed_code = final_state.get("fix_code", original_code)
    diff = _generate_diff(original_code, fixed_code, language)

    # 确定最终状态
    if final_state.get("review_result") == "pass":
        final_state["status"] = "passed"
    elif iteration_count >= max_iterations:
        final_state["status"] = "max_reached"

    return {
        "final_state": final_state,
        "diff": diff,
        "iterations": iteration_count,
        "status": final_state["status"],
        "agent_logs": final_state.get("agent_logs", []),
        "review_history": final_state.get("review_history", []),
    }
