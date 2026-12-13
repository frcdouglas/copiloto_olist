"""Configurable LangChain LLM factory (Gemini, Groq, Ollama) with safe fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from src.config.settings import Settings, get_settings


@dataclass(frozen=True)
class LLMSelection:
    chat_model: BaseChatModel | None
    provider: str
    model_name: str
    is_live_llm: bool
    reason: str


def build_chat_model(settings: Settings | None = None) -> LLMSelection:
    """Instantiate configured LangChain chat model or return grounded fallback mode."""
    cfg = settings or get_settings()
    provider = cfg.llm_provider.strip().lower()

    if provider == "gemini":
        if not cfg.gemini_api_key.strip():
            return LLMSelection(
                chat_model=None,
                provider="grounded_fallback",
                model_name="extractive-policy-synthesizer",
                is_live_llm=False,
                reason="GEMINI_API_KEY not configured in .env",
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=cfg.gemini_model,
            google_api_key=cfg.gemini_api_key,
            temperature=0.15,
            max_retries=2,
        )
        return LLMSelection(
            chat_model=llm,
            provider="gemini",
            model_name=cfg.gemini_model,
            is_live_llm=True,
            reason="ok",
        )

    if provider == "groq":
        if not cfg.groq_api_key.strip():
            return LLMSelection(
                chat_model=None,
                provider="grounded_fallback",
                model_name="extractive-policy-synthesizer",
                is_live_llm=False,
                reason="GROQ_API_KEY not configured in .env",
            )
        from langchain_groq import ChatGroq

        llm = ChatGroq(
            model=cfg.groq_model,
            api_key=cfg.groq_api_key,
            temperature=0.15,
            max_retries=2,
        )
        return LLMSelection(
            chat_model=llm,
            provider="groq",
            model_name=cfg.groq_model,
            is_live_llm=True,
            reason="ok",
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        llm: Any = ChatOllama(
            model=cfg.ollama_model,
            base_url=cfg.ollama_base_url,
            temperature=0.15,
        )
        return LLMSelection(
            chat_model=llm,
            provider="ollama",
            model_name=cfg.ollama_model,
            is_live_llm=True,
            reason="ok",
        )

    return LLMSelection(
        chat_model=None,
        provider="grounded_fallback",
        model_name="extractive-policy-synthesizer",
        is_live_llm=False,
        reason=f"Unsupported LLM_PROVIDER='{cfg.llm_provider}'",
    )
