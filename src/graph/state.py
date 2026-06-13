"""
LangGraph 状态定义
================
定义调试工作流中所有节点共享的状态 TypedDict。
"""

from typing import TypedDict, List, Optional, Annotated
import operator


class DebugState(TypedDict):
    """代码调试工作流的状态类型。

    所有字段分为：输入类、解析器输出类、修复器输出类、
    审核器输出类、图控制类、日志类。
    """

    # ========== 输入字段 ==========
    original_code: str
    """用户输入的原始代码。"""

    language: str
    """编程语言（如 python, javascript, java 等）。"""

    error_description: Optional[str]
    """用户对错误的描述（可选）。"""

    # ========== 解析器输出字段 ==========
    error_type: str
    """错误类型：syntax / logic / runtime / security / performance。"""

    error_location: str
    """错误位置描述（行号、函数名等）。"""

    error_severity: str
    """严重程度：critical / high / medium / low。"""

    error_analysis: str
    """详细错误分析内容（JSON 字符串）。"""

    parser_confidence: float
    """解析器对该分析的信心评分 (0.0 - 1.0)。"""

    # ========== 修复器输出字段 ==========
    fix_code: str
    """修复后的完整代码。"""

    fix_explanation: str
    """修复说明与解释。"""

    changes_made: List[str]
    """具体的改动列表。"""

    fixer_confidence: float
    """修复器对修复方案的信心评分 (0.0 - 1.0)。"""

    # ========== 审核器输出字段 ==========
    review_result: str
    """审核结果：'pass' 或 'fail'。"""

    review_confidence: float
    """审核器信心评分 (0.0 - 1.0)。"""

    review_feedback: str
    """审核反馈（不合格时传回修复器）。"""

    review_suggestions: Annotated[List[str], operator.add]
    """改进建议列表（在循环中累加）。"""

    # ========== 图控制字段 ==========
    iteration_count: int
    """当前迭代次数（从 1 开始）。"""

    max_iterations: int
    """最大迭代次数。"""

    confidence_threshold: float
    """审核通过的最小信心阈值。"""

    status: str
    """当前流程状态：'running' | 'passed' | 'max_reached' | 'error'。"""

    # ========== 日志字段 ==========
    agent_logs: Annotated[List[dict], operator.add]
    """各代理的推理日志列表（在循环中累加）。"""

    review_history: Annotated[List[dict], operator.add]
    """审核历史记录（在循环中累加）。"""

    diff_output: Optional[str]
    """原始代码与修复代码的 diff 对比结果。"""
