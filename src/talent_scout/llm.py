"""Provider-agnostic LLM access."""

from __future__ import annotations

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from talent_scout.config import get_settings


def get_llm() -> BaseChatModel:
    """Build the chat model from environment settings."""
    s = get_settings()
    if not (s.llm_provider and s.llm_model and s.llm_api_key):
        raise RuntimeError("Set LLM_PROVIDER/LLM_MODEL/LLM_API_KEY in .env")
    return init_chat_model(s.llm_model, model_provider=s.llm_provider, api_key=s.llm_api_key)


def structured(llm: BaseChatModel, schema: type) -> Runnable:
    """Return a runnable that produces `schema` via structured output."""
    return llm.with_structured_output(schema)


def structured_with_retry(llm: BaseChatModel, schema: type, prompt: str) -> Any:
    """Structured output with one retry that tells the model what was wrong."""
    try:
        return structured(llm, schema).invoke(prompt)
    except Exception as exc:
        return structured(llm, schema).invoke(
            prompt + f"\nThe previous output was invalid: {exc}\nReturn valid JSON for the schema."
        )
