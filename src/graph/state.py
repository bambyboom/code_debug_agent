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

    error_category: str
    """错误子类别细分，如 '除零错误'、'空指针引用'、'类型不匹配' 等。"""

    error_location: str
    """错误位置描述（行号、函数名等）。"""

    error_severity: str
    """严重程度：critical / high / medium / low。"""

    severity_assessment: str
    """严重程度评估理由：说明为何定级、潜在影响范围与业务风险。"""

    root_cause: str
    """根本原因分析：追溯错误的根本原因，区分直接原因与深层根因。"""

    affected_locations: List[dict]
    """受影响代码位置的结构化列表。
    每项格式: {"line": int, "function": str, "file": str, "description": str}
    """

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

    context_analysis: str
    """上下文感知分析：说明生成修复时如何考虑周围代码、
    调用链、依赖关系等上下文信息。"""

    minimal_change_justification: str
    """最小变更优化说明：解释为何这些修改是解决问题所需的最小变更，
    以及为何没有额外修改其他部分。"""

    style_analysis: str
    """风格保持分析：说明修复代码如何保持原有命名规范、
    缩进风格、注释风格和代码组织方式。"""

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

    logic_verification: str
    """逻辑验证结果：验证修复逻辑的正确性，包括控制流、
    数据流、边界条件和异常路径的检查结论。"""

    side_effect_analysis: str
    """副作用分析：检查修复是否引入新的副作用，
    对现有功能的影响评估，以及兼容性分析。"""

    best_practice_feedback: str
    """最佳实践反馈：指出代码是否遵循行业最佳实践，
    包括设计模式、代码规范、可维护性等方面。"""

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
