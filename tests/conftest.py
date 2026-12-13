"""Shared test fixtures: a structured-output fake LLM and a recording jobs tool."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool


class _StructuredResult:
    def __init__(self, llm, schema):
        self.llm = llm
        self.schema = schema

    def invoke(self, prompt, *args, **kwargs):
        queue = self.llm.structured_responses.get(self.schema)
        if queue is None:
            raise ValueError(f"no structured response for {self.schema}")
        if isinstance(queue, list):
            if not queue:
                raise ValueError("structured response queue exhausted")
            item = queue.pop(0)
        else:
            item = queue
        if isinstance(item, Exception):
            raise item
        return item


class FakeStructuredLLM:
    """Minimal stand-in for a chat model with tools + structured output."""

    def __init__(self, responses=None, structured_responses=None):
        self.responses = list(responses or [])
        self.structured_responses = {
            k: (list(v) if isinstance(v, list) else v)
            for k, v in (structured_responses or {}).items()
        }
        self.bound_tools = []
        self.seen: list[list] = []

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def with_structured_output(self, schema):
        return _StructuredResult(self, schema)

    def invoke(self, messages, *args, **kwargs):
        self.seen.append(list(messages))
        if self.responses:
            return self.responses.pop(0)
        return AIMessage(content="")


def _make_tool(raw_results, recorder):
    @tool
    def search_jobs(
        what: str,
        where: str,
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
        country: str = "",
    ) -> list[dict]:
        """Search live job postings."""
        recorder.append(
            {
                "what": what,
                "where": where,
                "max_days_old": max_days_old,
                "results_per_page": results_per_page,
                "page": page,
                "country": country,
            }
        )
        return list(raw_results)

    return search_jobs


def raw_posting(i: int) -> dict:
    return {
        "id": f"job{i}",
        "title": "Data Analyst",
        "company": {"display_name": f"Co{i % 3}"},
        "location": {"display_name": "Bangalore"},
        "description": "Python SQL dashboards",
        "salary_min": 1_000_000 + i,
        "salary_max": 1_200_000 + i,
        "created": "2026-01-01",
        "redirect_url": f"https://example.test/{i}",
    }


@pytest.fixture
def raw_postings():
    return [raw_posting(i) for i in range(12)]


@pytest.fixture
def tool_bundle(raw_postings):
    recorder: list[dict] = []
    return _make_tool(raw_postings, recorder), recorder


@pytest.fixture
def fake_tool(tool_bundle):
    return tool_bundle[0]


@pytest.fixture
def tool_recorder(tool_bundle):
    return tool_bundle[1]


@pytest.fixture
def fake_llm():
    return FakeStructuredLLM()


@pytest.fixture
def thin_bundle():
    recorder: list[dict] = []
    return _make_tool([raw_posting(i) for i in range(3)], recorder), recorder


@pytest.fixture
def thin_tool(thin_bundle):
    return thin_bundle[0]


@pytest.fixture
def thin_recorder(thin_bundle):
    return thin_bundle[1]


@pytest.fixture
def shrinking_bundle():
    """A tool whose pages get thinner each call: 8, then 5, then 0."""
    pages = [
        [raw_posting(i) for i in range(8)],
        [raw_posting(20 + i) for i in range(5)],
        [],
    ]
    counter = {"n": 0}
    recorder: list[dict] = []

    @tool
    def search_jobs(
        what: str,
        where: str,
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
        country: str = "",
    ) -> list[dict]:
        """Search live job postings."""
        recorder.append({"page": page, "max_days_old": max_days_old})
        i = counter["n"]
        counter["n"] += 1
        return pages[min(i, len(pages) - 1)]

    return search_jobs, recorder


@pytest.fixture
def shrinking_tool(shrinking_bundle):
    return shrinking_bundle[0]


@pytest.fixture
def messy_tool():
    """A tool returning one unmappable record plus 12 good ones."""
    bad = {
        "id": "bad",
        "title": "x",
        "company": {"display_name": "c"},
        "location": {"display_name": "l"},
        "description": "d",
        "salary_min": "not-a-number",
        "salary_max": None,
        "created": 12345,
        "redirect_url": "https://bad",
    }
    recorder: list[dict] = []
    return _make_tool([bad] + [raw_posting(i) for i in range(12)], recorder)
