"""
Streamlit 交互界面
==================
三智能体代码调试工具的可视化 Web 界面。
"""

import sys
import os
import json
import uuid
from datetime import datetime
from pathlib import Path

# 将项目根目录加入 Python 路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import asyncio

from src.llm.provider import LLMProvider, MODEL_LISTS, DEFAULT_MODELS
from src.graph.workflow import run_debug_session


# ========== 页面配置 ==========
st.set_page_config(
    page_title="AI智能代码调试器",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ========== 样式 ==========
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .agent-card {
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .parser-card { border-left: 4px solid #2196F3; }
    .fixer-card { border-left: 4px solid #4CAF50; }
    .reviewer-card { border-left: 4px solid #FF9800; }
    .confidence-high { color: #4CAF50; font-weight: bold; }
    .confidence-medium { color: #FF9800; font-weight: bold; }
    .confidence-low { color: #f44336; font-weight: bold; }
    .diff-add { background-color: #e6ffed; }
    .diff-remove { background-color: #ffeef0; }
    .status-passed {
        background: #e8f5e9;
        border: 2px solid #4CAF50;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .status-failed {
        background: #ffebee;
        border: 2px solid #f44336;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .status-error {
        background: #ffebee;
        border: 2px solid #d32f2f;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# ========== 初始化会话状态 ==========
def init_session_state():
    """初始化 Streamlit 会话状态。"""
    defaults = {
        "debug_history": [],       # 调试历史记录
        "current_result": None,    # 当前调试结果
        "is_running": False,       # 是否正在运行
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ========== 侧边栏：配置 ==========
with st.sidebar:
    st.title("⚙️ 调试配置")

    # LLM 提供商选择
    st.subheader("🤖 LLM 提供商")
    provider = st.radio(
        "选择 LLM 提供商",
        options=["deepseek", "openai", "anthropic"],
        format_func=lambda x: {
            "deepseek": "🔵 DeepSeek",
            "openai": "🟢 OpenAI",
            "anthropic": "🟣 Anthropic Claude",
        }[x],
        horizontal=True,
        label_visibility="collapsed",
    )

    # 模型选择
    available_models = MODEL_LISTS.get(provider, ["deepseek-chat"])
    default_model = DEFAULT_MODELS.get(provider, available_models[0])

    model = st.selectbox(
        "📦 选择模型",
        options=available_models,
        index=available_models.index(default_model) if default_model in available_models else 0,
    )

    # 分隔线
    st.divider()

    # 调试参数
    st.subheader("🎛️ 调试参数")

    language = st.selectbox(
        "📝 编程语言",
        options=["python", "javascript", "java", "go", "rust", "c", "cpp", "typescript", "other"],
        index=0,
    )

    max_iterations = st.slider(
        "🔄 最大迭代次数",
        min_value=1,
        max_value=10,
        value=3,
        help="允许三智能体循环的最大轮数",
    )

    confidence_threshold = st.slider(
        "🎯 审核信心阈值",
        min_value=0.5,
        max_value=1.0,
        value=0.7,
        step=0.05,
        help="审核代理对修复代码的综合信心评分需达到此阈值才算通过。"
        "阈值越高，审核越严格，可能需要更多轮迭代；"
        "阈值较低时审核更宽松，但可能漏过潜在问题。"
        "推荐范围：0.7-0.85",
    )

    st.divider()

    # Agent 温度设置（高级）
    with st.expander("高级：温度设置"):
        st.caption(
            "温度控制 LLM 输出的随机性。"
            "较低温度（0.0-0.3）输出更确定、一致，适合代码分析；"
            "较高温度（0.7-1.0）输出更多样、有创造性，适合头脑风暴。"
            "调试场景推荐使用较低温度以保证结果稳定。"
        )
        parser_temp = st.slider(
            "解析器温度",
            min_value=0.0, max_value=1.0, value=0.3, step=0.05,
            help="控制错误分析的输出随机性。低温度产生更一致的分析，高温度可能发现非常见问题。推荐 0.2-0.4"
        )
        fixer_temp = st.slider(
            "修复器温度",
            min_value=0.0, max_value=1.0, value=0.3, step=0.05,
            help="控制代码修复的输出随机性。低温度生成更保守的修复，高温度可能尝试非常规方案。推荐 0.2-0.4"
        )
        reviewer_temp = st.slider(
            "审核器温度",
            min_value=0.0, max_value=1.0, value=0.0, step=0.05,
            help="控制审核结果的输出随机性。建议使用 0 以获得最一致的审核结论。"
        )

    st.divider()

    # API Key 状态
    st.subheader("🔑 API Key 状态")
    env_key_map = {
        "deepseek": "DEEPSEEK_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }
    current_env_key = env_key_map.get(provider, "")
    has_key = bool(os.environ.get(current_env_key))

    if has_key:
        st.success(f"✅ {current_env_key} 已配置")
    else:
        st.error(f"❌ {current_env_key} 未配置")
        st.info(f"请在环境变量中设置 {current_env_key} 或创建 .env 文件")


# ========== 主区域标题 ==========
st.markdown(
    '<div class="main-header">'
    '<h1>AI智能代码调试器</h1>'
    '<p style="font-size: 1.1rem; opacity: 0.9;">'
    '粘贴有问题的代码和错误日志，AI 三智能体将协作帮您自动调试修复！</p>'
    '</div>',
    unsafe_allow_html=True,
)


# ========== 双列输入区 ==========
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("📋 输入代码")
    code_input = st.text_area(
        "请粘贴需要调试的代码",
        height=300,
        placeholder="# 在此输入需要调试的代码...\n\n# 示例：\ndef divide(a, b):\n    return a / b\n\nresult = divide(10, 0)\nprint(result)",
        label_visibility="collapsed",
    )

with col2:
    st.subheader("🐞 错误描述")
    error_desc = st.text_area(
        "描述你遇到的问题（可选）",
        height=300,
        placeholder="代码运行报错：\nZeroDivisionError: division by zero\n\n请修复这个除零错误...",
        label_visibility="collapsed",
    )


# ========== 调试按钮 ==========
button_col1, button_col2, button_col3 = st.columns([1, 2, 1])
with button_col2:
    start_debug = st.button(
        "🚀 开始智能调试",
        type="primary",
        use_container_width=True,
        disabled=not code_input.strip(),
    )


# ========== 运行调试流程 ==========
if start_debug and code_input.strip():
    # 验证 API Key
    env_key_map_full = {
        "deepseek": "DEEPSEEK_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }
    required_key = env_key_map_full.get(provider, "")
    if not os.environ.get(required_key):
        st.error(f"❌ 环境变量 {required_key} 未设置，请先配置 API Key 后再运行。")
        st.stop()

    st.session_state.is_running = True
    st.session_state.current_result = None  # 清除旧结果

    # 显示执行状态
    status_container = st.empty()
    progress_container = st.empty()

    status_container.info(f"🔄 正在使用 **{provider} / {model}** 进行调试...")
    progress_bar = progress_container.progress(0, text="准备中...")

    # 运行异步调试
    async def run_debug():
        thread_id = f"debug_{uuid.uuid4().hex[:8]}"
        try:
            result = await run_debug_session(
                original_code=code_input,
                language=language,
                error_description=error_desc if error_desc else None,
                llm_provider=provider,
                llm_model=model,
                max_iterations=max_iterations,
                confidence_threshold=confidence_threshold,
                parser_temperature=parser_temp,
                fixer_temperature=fixer_temp,
                reviewer_temperature=reviewer_temp,
                thread_id=thread_id,
            )
            return result
        except Exception as e:
            return {"status": "error", "error": str(e)}

    # 运行
    with st.spinner("智能体正在协作调试中..."):
        try:
            result = asyncio.run(run_debug())
            progress_bar.progress(1.0, text="✅ 调试完成")

            if result.get("status") == "error":
                st.error(f"调试过程出错：{result.get('error', '未知错误')}")
                st.stop()

            # 持久保存结果到 session_state
            st.session_state.current_result = result

            # 保存到历史
            final_state = result.get("final_state", {})
            history_entry = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "language": language,
                "provider": provider,
                "model": model,
                "status": result.get("status", "error"),
                "iterations": result.get("iterations", 0),
                "confidence": final_state.get("review_confidence", 0.0),
                "original_code": code_input[:200] + "..." if len(code_input) > 200 else code_input,
                "result": result,
            }
            st.session_state.debug_history.insert(0, history_entry)
            st.session_state.debug_history = st.session_state.debug_history[:20]

        except Exception as e:
            progress_bar.progress(1.0, text="❌ 调试失败")
            st.error(f"调试过程中发生错误：{str(e)}")
            import traceback
            with st.expander("详细错误信息"):
                st.code(traceback.format_exc())

    st.session_state.is_running = False


# ========== 展示调试结果（持久化，不随界面交互消失） ==========
if st.session_state.current_result is not None:
    result = st.session_state.current_result
    final_state = result.get("final_state", {})
    iterations = result.get("iterations", 0)
    status = result.get("status", "error")
    fix_code = final_state.get("fix_code", "")

    st.markdown("---")
    st.subheader("📊 调试结果")

    # 迭代信息
    st.caption(f"共经历 {iterations} 轮迭代 | 最终状态: {status}")

    st.markdown("---")

    # 1. 错误原因
    st.markdown("### 🎯 错误原因")
    root_cause = final_state.get("root_cause", "")
    if root_cause:
        st.markdown(root_cause)
    else:
        err_type = final_state.get("error_type", "")
        err_cat = final_state.get("error_category", "")
        err_loc = final_state.get("error_location", "")
        err_sev = final_state.get("error_severity", "")
        if err_type or err_cat:
            st.markdown(f"**类型**: {err_type} / {err_cat}")
        if err_loc:
            st.markdown(f"**位置**: {err_loc}")
        if err_sev:
            st.markdown(f"**严重程度**: {err_sev}")
        if not any([root_cause, err_type, err_cat]):
            st.info("暂无错误原因分析")
    if final_state.get("severity_assessment"):
        with st.expander("严重程度评估详情"):
            st.markdown(final_state["severity_assessment"])

    st.markdown("---")

    # 2. 修改建议
    st.markdown("### 💡 修改建议")
    fix_explanation = final_state.get("fix_explanation", "")
    changes_made = final_state.get("changes_made", [])
    if fix_explanation:
        st.markdown(fix_explanation)
    if changes_made:
        st.markdown("**具体改动**:")
        for c in changes_made:
            st.markdown(f"- {c}")
    if not fix_explanation and not changes_made:
        st.info("暂无修改建议")

    st.markdown("---")

    # 3. 修改后的代码
    st.markdown("### 📝 修改后的代码")
    if fix_code:
        st.code(fix_code, language=language if language != "other" else None)
    else:
        st.info("暂无修复代码")





# ========== 底部：AI 修复信心 ==========
if st.session_state.debug_history:
    latest = st.session_state.debug_history[0]
    conf = latest.get("confidence", 0.0)
    conf_pct = f"{conf:.0%}"
    if conf >= 0.8:
        conf_color = "#2e7d32"
        conf_bg = "#e8f5e9"
    elif conf >= 0.6:
        conf_color = "#e65100"
        conf_bg = "#fff3e0"
    else:
        conf_color = "#c62828"
        conf_bg = "#ffebee"
    st.markdown("---")
    st.markdown(
        f'<div style="text-align: center; padding: 1.5rem; background: {conf_bg}; '
        f'border-radius: 10px; margin-bottom: 1rem;">'
        f'<p style="font-size: 0.9rem; color: #666; margin: 0;">AI 对此次修复的信心程度</p>'
        f'<p style="font-size: 2.5rem; font-weight: bold; color: {conf_color}; margin: 0.3rem 0;">{conf_pct}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ========== 页脚 ==========
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #999; font-size: 0.85rem;'>"
    "AI智能代码调试器 · 基于 LangGraph + Streamlit 构建"
    "</p>",
    unsafe_allow_html=True,
)
