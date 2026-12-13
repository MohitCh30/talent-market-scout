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


def test_get_llm_passes_key_and_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("LLM_API_KEY", "dummy-key")
    captured = {}

    def fake_init(model, **kwargs):
        captured["model"] = model
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("talent_scout.llm.init_chat_model", fake_init)
    get_llm()
    assert captured["model"] == "some-model"
    assert captured["model_provider"] == "nvidia"
    assert captured["api_key"] == "dummy-key"
