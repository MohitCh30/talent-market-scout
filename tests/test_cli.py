import typer

from talent_scout.cli import run_once
from talent_scout.schemas import MarketBrief


def test_run_once_with_answers_does_not_prompt(fake_llm, fake_tool, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("should not prompt when answers are supplied")

    monkeypatch.setattr(typer, "prompt", boom)
    brief = run_once(
        "Engineer",
        "Texas",
        fake_llm,
        fake_tool,
        answers={
            "role": "Software Engineer",
            "location": "Austin, Texas",
            "seniority": "senior",
        },
    )
    assert isinstance(brief, MarketBrief)
