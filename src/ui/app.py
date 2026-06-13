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
    page_title="🐛 智能代码调试工具",
    page_icon="🐛",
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
        background: #fff3e0;
        border: 2px solid #FF9800;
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
    st.image("https://img.icons8.com/color/96/000000/bug.png", width=64)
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
        help="审核代理的信心评分需达到此值才算通过",
    )

    st.divider()

    # Agent 温度设置（高级）
    with st.expander("🌡️ 高级：温度设置"):
        parser_temp = st.slider(
            "解析器温度",
            min_value=0.0, max_value=1.0, value=0.3, step=0.05,
            help="越高输出越具创造性"
        )
        fixer_temp = st.slider(
            "修复器温度",
            min_value=0.0, max_value=1.0, value=0.3, step=0.05,
        )
        reviewer_temp = st.slider(
            "审核器温度",
            min_value=0.0, max_value=1.0, value=0.0, step=0.05,
            help="审核建议使用 0 以获得一致结果"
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
    '<h1>🐛 三智能体自主代码调试工具</h1>'
    '<p style="font-size: 1.1rem; opacity: 0.9;">'
    '解析器代理 → 修复代理 → 审核代理 · 循环迭代直到完美</p>'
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

    # 显示执行状态
    status_container = st.empty()
    progress_container = st.empty()

    status_container.info(f"🔄 正在使用 **{provider} / {model}** 进行调试...")

    # 创建进度容器（将根据实际迭代更新）
    progress_bar = progress_container.progress(0, text="准备中...")

    # 结果展示区
    results_area = st.container()

    # 为每个迭代创建结果占位
    iteration_placeholders = []
    with results_area:
        for i in range(max_iterations):
            placeholder = st.empty()
            iteration_placeholders.append(placeholder)

    # 最终结果区
    final_result_area = st.empty()

    # 运行异步调试
    async def run_debug():
        thread_id = f"debug_{uuid.uuid4().hex[:8]}"

        # 在结果区预创建迭代状态
        logs_buffer = []
        final_data = {"status": "running", "iterations": 0}

        async def stream_callback(event_data):
            """处理流式事件更新 UI。"""
            for node_name, state_update in event_data.items():
                if node_name in ("parser", "fixer", "reviewer"):
                    logs_buffer.append({
                        "node": node_name,
                        "update": state_update,
                    })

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

            # 更新进度条到完成
            progress_bar.progress(1.0, text="✅ 调试完成")

            # 获取日志和状态
            agent_logs = result.get("agent_logs", [])
            review_history = result.get("review_history", [])
            final_state = result.get("final_state", {})
            iterations = result.get("iterations", 0)
            status = result.get("status", "error")

            if status == "error":
                st.error(f"调试过程出错：{result.get('error', '未知错误')}")
                st.stop()

            # ===== 展示每个代理的输出 =====
            with results_area:
                st.markdown("---")
                st.subheader("📊 调试过程详解")

                # 按迭代分组日志
                logs_by_iteration = {}
                for log in agent_logs:
                    it = log.get("iteration", 1)
                    if it not in logs_by_iteration:
                        logs_by_iteration[it] = []
                    logs_by_iteration[it].append(log)

                # 显示总迭代进度
                st.metric(
                    label="实际迭代次数",
                    value=f"{iterations} / {max_iterations}",
                )

                col_prog = st.columns(max_iterations)
                for i in range(max_iterations):
                    with col_prog[i]:
                        if i < iterations:
                            st.success(f"第{i+1}轮 ✅")
                        elif i == iterations and status == "max_reached":
                            st.warning(f"第{i+1}轮 ⚠️")
                        else:
                            st.info(f"第{i+1}轮 ⬜")

                st.markdown("---")

                # 展示每次迭代的详细过程
                for iter_num in range(1, iterations + 1):
                    iter_logs = logs_by_iteration.get(iter_num, [])

                    with st.expander(f"🔄 第 {iter_num} 轮迭代", expanded=(iter_num == iterations)):
                        agent_cols = st.columns(3)

                        # 解析器
                        with agent_cols[0]:
                            st.markdown("##### 🔍 解析器代理")
                            parser_log = next(
                                (l for l in iter_logs if l.get("agent") == "parser"), None
                            )
                            if parser_log:
                                confidence = parser_log.get("confidence", 0.0)
                                conf_class = (
                                    "confidence-high" if confidence >= 0.8
                                    else "confidence-medium" if confidence >= 0.6
                                    else "confidence-low"
                                )
                                st.markdown(
                                    f"**信心评分**: <span class='{conf_class}'>{confidence:.2f}</span>",
                                    unsafe_allow_html=True,
                                )
                                st.markdown(f"**错误类型**: {final_state.get('error_type', 'N/A')}")
                                st.markdown(f"**严重程度**: {final_state.get('error_severity', 'N/A')}")
                                with st.expander("推理详情"):
                                    st.text(parser_log.get("reasoning", "")[:500])

                        # 修复器
                        with agent_cols[1]:
                            st.markdown("##### 🔧 修复代理")
                            fixer_log = next(
                                (l for l in iter_logs if l.get("agent") == "fixer"), None
                            )
                            if fixer_log:
                                confidence = fixer_log.get("confidence", 0.0)
                                conf_class = (
                                    "confidence-high" if confidence >= 0.8
                                    else "confidence-medium" if confidence >= 0.6
                                    else "confidence-low"
                                )
                                st.markdown(
                                    f"**信心评分**: <span class='{conf_class}'>{confidence:.2f}</span>",
                                    unsafe_allow_html=True,
                                )
                                st.markdown(f"**修复说明**: {final_state.get('fix_explanation', 'N/A')[:200]}")
                                with st.expander("推理详情"):
                                    st.text(fixer_log.get("reasoning", "")[:500])

                        # 审核器
                        with agent_cols[2]:
                            st.markdown("##### ✅ 审核代理")
                            reviewer_log = next(
                                (l for l in iter_logs if l.get("agent") == "reviewer"), None
                            )
                            if reviewer_log:
                                confidence = reviewer_log.get("confidence", 0.0)
                                conf_class = (
                                    "confidence-high" if confidence >= 0.8
                                    else "confidence-medium" if confidence >= 0.6
                                    else "confidence-low"
                                )
                                st.markdown(
                                    f"**信心评分**: <span class='{conf_class}'>{confidence:.2f}</span>",
                                    unsafe_allow_html=True,
                                )
                                # 找到迭代对应的审核历史
                                iter_history = next(
                                    (h for h in review_history if h.get("iteration") == iter_num), {}
                                )
                                st.markdown(f"**审核结果**: {'✅ 通过' if iter_history.get('result') == 'pass' else '❌ 未通过'}")
                                st.markdown(f"**反馈**: {iter_history.get('feedback', 'N/A')[:200]}")

                                # 四维评分
                                with st.expander("📊 四维评分"):
                                    dims = {
                                        "正确性": iter_history.get("correctness_score", 0),
                                        "完整性": iter_history.get("completeness_score", 0),
                                        "安全性": iter_history.get("security_score", 0),
                                        "代码质量": iter_history.get("quality_score", 0),
                                    }
                                    for dim_name, dim_score in dims.items():
                                        st.metric(label=dim_name, value=f"{dim_score:.2f}")

                                with st.expander("推理详情"):
                                    st.text(reviewer_log.get("reasoning", "")[:500])

            # ===== 最终结果展示 =====
            with final_result_area:
                st.markdown("---")

                if status == "passed":
                    st.markdown(
                        '<div class="status-passed">'
                        '<h2>🎉 调试成功！代码审核通过</h2>'
                        f'<p>共经历 {iterations} 轮迭代，最终信心评分：{final_state.get("review_confidence", 0):.2f}</p>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                elif status == "max_reached":
                    st.markdown(
                        '<div class="status-failed">'
                        '<h2>⚠️ 达到最大迭代次数</h2>'
                        f'<p>共经历 {iterations} 轮迭代，最终信心评分：{final_state.get("review_confidence", 0):.2f}</p>'
                        '<p>建议手动检查修复结果或增加迭代次数重试</p>'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                # 代码对比
                st.subheader("🔍 代码对比")

                diff_tab, side_by_side_tab = st.tabs(["Diff 视图", "并排对比"])

                with diff_tab:
                    diff_text = result.get("diff", "无差异")
                    if diff_text and diff_text != "无差异":
                        st.code(diff_text, language="diff")
                    else:
                        st.info("原始代码与修复代码无差异")

                with side_by_side_tab:
                    s_col1, s_col2 = st.columns(2)
                    with s_col1:
                        st.markdown("**❌ 原始代码**")
                        st.code(code_input, language=language if language != "other" else None)
                    with s_col2:
                        st.markdown("**✅ 修复代码**")
                        fix_code = final_state.get("fix_code", code_input)
                        st.code(fix_code, language=language if language != "other" else None)

                # 复制修复代码按钮
                if fix_code and fix_code != code_input:
                    st.download_button(
                        label="📥 下载修复后的代码",
                        data=fix_code,
                        file_name=f"fixed_code.{language if language != 'other' else 'txt'}",
                        mime="text/plain",
                    )

            # 保存到历史
            history_entry = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "language": language,
                "provider": provider,
                "model": model,
                "status": status,
                "iterations": iterations,
                "confidence": final_state.get("review_confidence", 0.0),
                "original_code": code_input[:200] + "..." if len(code_input) > 200 else code_input,
                "result": result,
            }
            st.session_state.debug_history.insert(0, history_entry)
            # 最多保留 20 条历史
            st.session_state.debug_history = st.session_state.debug_history[:20]

        except Exception as e:
            progress_bar.progress(1.0, text="❌ 调试失败")
            st.error(f"调试过程中发生错误：{str(e)}")
            import traceback
            with st.expander("详细错误信息"):
                st.code(traceback.format_exc())

    st.session_state.is_running = False


# ========== 多代理工作流示意 ==========
with st.expander("📐 查看工作流架构", expanded=False):
    st.markdown("""
    ### 三智能体循环调试工作流

    ```
    ┌─────────────────────────────────────────────────────────┐
    │                      START                              │
    │                        │                                │
    │                        ▼                                │
    │              ┌──────────────────┐                       │
    │              │  🔍 解析器代理    │  识别错误类型、       │
    │              │  Parser Agent    │  位置、严重程度       │
    │              └────────┬─────────┘                       │
    │                       │                                 │
    │                       ▼                                 │
    │              ┌──────────────────┐                       │
    │      ┌──────│  🔧 修复代理    │                        │
    │      │       │  Fixer Agent    │  生成修复代码          │
    │      │       └────────┬─────────┘                       │
    │      │                │                                 │
    │      │                ▼                                 │
    │      │       ┌──────────────────┐                       │
    │      │       │  ✅ 审核代理    │   验证修复质量         │
    │      │       │  Reviewer Agent │   四维评分             │
    │      │       └────────┬─────────┘                       │
    │      │                │                                 │
    │      │      ┌─────────┴─────────┐                       │
    │      │      │                   │                       │
    │      │      ▼                   ▼                       │
    │      │  (未通过)            (通过/达上限)                │
    │      │      │                   │                       │
    │      │      │ 携带反馈          ▼                       │
    │      └──────┘              ┌──────────┐                 │
    │                            │   END    │                 │
    │                            └──────────┘                 │
    └─────────────────────────────────────────────────────────┘
    ```

    ### 审核四维评分体系

    | 维度 | 权重 | 说明 |
    |------|------|------|
    | **正确性** | 40% | 修复是否完全解决原问题，逻辑是否正确 |
    | **完整性** | 25% | 是否覆盖所有问题，代码是否完整可运行 |
    | **安全性** | 20% | 是否引入安全漏洞，输入验证是否充分 |
    | **代码质量** | 15% | 风格一致性、最佳实践、可维护性 |
    """)

    # 最近一次调试的日志 JSON
    if st.session_state.debug_history:
        latest = st.session_state.debug_history[0]
        with st.expander("🔍 查看最近一次调试的完整 JSON 输出"):
            st.json({
                "status": latest["status"],
                "iterations": latest["iterations"],
                "confidence": latest["confidence"],
                "agent_logs": latest["result"].get("agent_logs", []),
                "review_history": latest["result"].get("review_history", []),
            })


# ========== 底部：调试历史 ==========
with st.expander("📜 调试历史记录"):
    if not st.session_state.debug_history:
        st.info("暂无调试历史")
    else:
        for idx, entry in enumerate(st.session_state.debug_history):
            status_emoji = {
                "passed": "✅",
                "max_reached": "⚠️",
                "error": "❌",
            }.get(entry["status"], "❓")

            col_h1, col_h2, col_h3, col_h4 = st.columns([2, 1, 1, 1])
            with col_h1:
                st.markdown(
                    f"{status_emoji} **{entry['timestamp']}** - "
                    f"{entry['language']} · {entry['provider']}/{entry['model']}"
                )
            with col_h2:
                st.markdown(f"迭代: {entry['iterations']}")
            with col_h3:
                st.markdown(f"信心: {entry['confidence']:.2f}")
            with col_h4:
                if st.button(f"查看详情", key=f"history_{idx}"):
                    st.session_state.selected_history = idx

            if idx < len(st.session_state.debug_history) - 1:
                st.divider()

        # 查看选中的历史记录详情
        if "selected_history" in st.session_state:
            selected_idx = st.session_state.selected_history
            if selected_idx < len(st.session_state.debug_history):
                entry = st.session_state.debug_history[selected_idx]
                st.markdown("---")
                st.subheader(f"📋 历史详情 - {entry['timestamp']}")
                st.markdown(f"**原始代码片段**: `{entry['original_code']}`")
                if entry["status"] == "passed":
                    fix_code = entry["result"]["final_state"].get("fix_code", "")
                    if fix_code:
                        st.code(fix_code, language=entry["language"])


# ========== 页脚 ==========
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #999; font-size: 0.85rem;'>"
    "🐛 三智能体自主代码调试工具 · 基于 LangGraph + Streamlit 构建"
    "</p>",
    unsafe_allow_html=True,
)
