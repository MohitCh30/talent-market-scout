from talent_scout.tools import adzuna
from talent_scout.tools.adzuna import make_jobs_tool, map_adzuna_result


class FakeResp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload

    def json(self):
        return self._payload


def raw(i=0):
    return {
        "id": f"job{i}",
        "title": "Data Analyst",
        "company": {"display_name": "Acme"},
        "location": {"display_name": "Bangalore"},
        "description": "<p>Python</p>",
        "salary_min": 1000000,
        "salary_max": 1200000,
        "created": "2026-01-01",
        "redirect_url": f"https://example.test/{i}",
    }


def test_map_result_fields():
    p = map_adzuna_result(raw(), "in")
    assert p["id"] == "job0"
    assert p["salary_currency"] == "INR"
    assert p["salary_period"] == "year"
    assert "<p>" not in p["description"]


def test_search_returns_results_on_200(monkeypatch):
    monkeypatch.setattr(adzuna.requests, "get", lambda *a, **k: FakeResp(200, {"results": [raw()]}))
    tool = make_jobs_tool("id", "key", "in")
    out = tool.invoke({"what": "Data Analyst", "where": "Bangalore"})
    assert len(out) == 1


def test_search_returns_empty_after_429(monkeypatch):
    monkeypatch.setattr(adzuna.requests, "get", lambda *a, **k: FakeResp(429, {}))
    monkeypatch.setattr(adzuna.time, "sleep", lambda *_: None)
    tool = make_jobs_tool("id", "key", "in")
    assert tool.invoke({"what": "Data Analyst", "where": "Bangalore"}) == []
