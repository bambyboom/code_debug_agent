"""
LLM 提供商工厂模块
================
统一创建不同 LLM 提供商的 ChatModel 实例。
支持：OpenAI (含 DeepSeek 等兼容接口)、Anthropic Claude。
"""

import os
from typing import Optional, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

# 支持的提供商类型
ProviderType = Literal["openai", "deepseek", "anthropic"]

# 各提供商的默认模型
DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "deepseek": "deepseek-chat",
    "anthropic": "claude-sonnet-4-6",
}

# 各提供商的模型列表
MODEL_LISTS = {
    "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"],
    "deepseek": ["deepseek-chat", "deepseek-v4-pro"],
    "anthropic": ["claude-sonnet-4-6", "claude-opus-4-8"],
}

# DeepSeek API 基础 URL
DEEPSEEK_BASE_URL = "https://api.deepseek.com"


class LLMProvider:
    """LLM 提供商工厂类。

    根据提供商名称创建对应的 ChatModel 实例，
    自动从环境变量读取 API Key。

    Usage:
        llm = LLMProvider.create("deepseek", "deepseek-chat", temperature=0.3)
        llm = LLMProvider.create("openai", "gpt-4o")
        llm = LLMProvider.create("anthropic", "claude-opus-4-8")
    """

    @staticmethod
    def create(
        provider: ProviderType = "deepseek",
        model: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> BaseChatModel:
        """创建 LLM 实例。

        Args:
            provider: 提供商名称 ('openai', 'deepseek', 'anthropic')
            model: 模型名称，为 None 时使用提供商默认模型
            temperature: 温度参数 (0.0 - 1.0)
            max_tokens: 最大输出 token 数

        Returns:
            BaseChatModel 实例

        Raises:
            ValueError: 提供商不支持或 API Key 未配置
        """
        model = model or DEFAULT_MODELS.get(provider, "gpt-4o-mini")

        if provider == "anthropic":
            return LLMProvider._create_anthropic(model, temperature, max_tokens)
        elif provider in ("openai", "deepseek"):
            return LLMProvider._create_openai_compatible(
                provider, model, temperature, max_tokens
            )
        else:
            raise ValueError(
                f"不支持的 LLM 提供商: {provider}。"
                f"可选: openai, deepseek, anthropic"
            )

    @staticmethod
    def _create_openai_compatible(
        provider: str, model: str, temperature: float, max_tokens: int
    ) -> ChatOpenAI:
        """创建 OpenAI 兼容的 ChatModel（含 DeepSeek）。"""
        env_key = "DEEPSEEK_API_KEY" if provider == "deepseek" else "OPENAI_API_KEY"
        api_key = os.environ.get(env_key)

        if not api_key:
            raise ValueError(
                f"未找到 {provider} 的 API Key。"
                f"请设置环境变量 {env_key}"
            )

        kwargs = {
            "model": model,
            "api_key": api_key,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        if provider == "deepseek":
            kwargs["base_url"] = DEEPSEEK_BASE_URL

        return ChatOpenAI(**kwargs)

    @staticmethod
    def _create_anthropic(
        model: str, temperature: float, max_tokens: int
    ) -> ChatAnthropic:
        """创建 Anthropic Claude ChatModel。"""
        api_key = os.environ.get("ANTHROPIC_API_KEY")

        if not api_key:
            raise ValueError(
                "未找到 Anthropic API Key。请设置环境变量 ANTHROPIC_API_KEY"
            )

        return ChatAnthropic(
            model=model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    @staticmethod
    def get_available_models(provider: ProviderType) -> list[str]:
        """获取指定提供商可用的模型列表。"""
        return MODEL_LISTS.get(provider, [])

    @staticmethod
    def get_default_model(provider: ProviderType) -> str:
        """获取指定提供商的默认模型。"""
        return DEFAULT_MODELS.get(provider, "gpt-4o-mini")
