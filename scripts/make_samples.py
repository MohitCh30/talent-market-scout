"""Generate the two sample runs using offline fixtures (no API keys needed).

Run from the repo root:  PYTHONPATH=src python scripts/make_samples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

from talent_scout.cli import run_once  # noqa: E402
from talent_scout.schemas import Analysis, Insight, MarketBrief, SkillCount  # noqa: E402


class _Structured:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, prompt, *args, **kwargs):
        if self.schema is Analysis:
            return Analysis(skills=[SkillCount(skill="SQL", count=8), SkillCount(skill="Python", count=5)])
        if self.schema is MarketBrief:
            return MarketBrief(
                summary="Offline-fixture brief: employers want SQL and Python; pay data is partial.",
                insights=[Insight(text="Demand is steady for this profile.")],
                recommended_title="Data Analyst",
                outlook_reason="placeholder",
            )
        raise ValueError("no fixture")


class FakeLLM:
    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema):
        return _Structured(schema)

    def invoke(self, messages, *args, **kwargs):
        return AIMessage(content="")


def _raw(i: int) -> dict:
    return {
        "id": f"sample-{i}",
        "title": "Data Analyst",
        "company": {"display_name": f"Company {i % 4}"},
        "location": {"display_name": "Bangalore"},
        "description": "SQL, Python, dashboards",
        "salary_min": 900000 + i * 10000,
        "salary_max": 1100000 + i * 10000,
        "created": "2026-01-01",
        "redirect_url": f"https://example.test/sample/{i}",
    }


@tool
def search_jobs(what: str, where: str, max_days_old: int = 30, results_per_page: int = 50, page: int = 1) -> list[dict]:
    """Search live job postings (offline fixture)."""
    return [_raw(i) for i in range(60)]


def main() -> None:
    run_once("Data Analyst", "Bangalore", FakeLLM(), search_jobs, out="samples/clear_request")
    run_once(
        "Engineer",
        "Texas",
        FakeLLM(),
        search_jobs,
        answers={"role": "Software Engineer", "location": "Austin, Texas"},
        out="samples/ambiguous_request",
    )
    for d in ("samples/clear_request", "samples/ambiguous_request"):
        Path(d, "questions.md").write_text(
            "# Generated with offline fixtures (no API keys).\n\n"
            + Path(d, "questions.md").read_text()
        )
    print("wrote samples/")


if __name__ == "__main__":
    main()
