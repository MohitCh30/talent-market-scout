import pytest

from talent_scout.llm import get_llm, structured
from talent_scout.schemas import Analysis


def test_get_llm_requires_env(monkeypatch):
    for key in ("LLM_PROVIDER", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError, match="LLM_PROVIDER"):
        get_llm()


def test_structured_returns_runnable(fake_llm):
    runnable = structured(fake_llm, Analysis)
    assert hasattr(runnable, "invoke")
