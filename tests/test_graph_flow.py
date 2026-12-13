from langchain_core.messages import AIMessage, ToolMessage

from talent_scout.graph import build_graph


def _run(llm, tool, role="Data Analyst", location="Bangalore"):
    graph = build_graph(llm, tool)
    return graph.invoke({"request": {"role": role, "location": location}})


def test_enough_postings_no_retry(fake_llm, fake_tool):
    out = _run(fake_llm, fake_tool)
    assert out["postings"] and out.get("retries", 0) == 0


def test_thin_postings_retry_twice(fake_llm, thin_tool):
    out = _run(fake_llm, thin_tool)
    assert out["retries"] == 2


def test_broaden_changes_the_query(fake_llm, thin_tool, thin_recorder):
    _run(fake_llm, thin_tool)
    assert thin_recorder[0]["max_days_old"] == 30
    assert thin_recorder[1]["max_days_old"] == 60


def test_broaden_does_not_discard_earlier_postings(fake_llm, shrinking_tool):
    out = _run(fake_llm, shrinking_tool)
    assert len(out["postings"]) >= 8  # union of pages, not just the last page


def test_model_tool_call_path(fake_llm, fake_tool, tool_recorder):
    fake_llm.responses = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_jobs",
                    "args": {"what": "Data Analyst", "where": "Bangalore"},
                    "id": "c1",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(content=""),
    ]
    out = _run(fake_llm, fake_tool)
    assert tool_recorder and tool_recorder[0]["what"] == "Data Analyst"
    assert out["postings"]


def test_model_error_does_not_crash(fake_llm, fake_tool):
    def boom(*args, **kwargs):
        raise RuntimeError("provider down")

    fake_llm.invoke = boom
    out = _run(fake_llm, fake_tool)
    assert out["postings"]  # fallback still gathered postings


def test_messy_posting_is_skipped(fake_llm, messy_tool):
    out = _run(fake_llm, messy_tool)
    assert len(out["postings"]) == 12  # the one bad record is dropped, not fatal


def test_country_override_in_tool_call(fake_llm, fake_tool, tool_recorder):
    fake_llm.responses = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_jobs",
                    "args": {"what": "x", "where": "y", "country": "zz"},
                    "id": "c1",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(content=""),
    ]
    _run(fake_llm, fake_tool)  # Bangalore -> in
    assert tool_recorder[0]["country"] == "in"


def test_unknown_tool_call_keeps_history_valid(fake_llm, fake_tool):
    fake_llm.responses = [
        AIMessage(
            content="",
            tool_calls=[{"name": "nope", "args": {}, "id": "c9", "type": "tool_call"}],
        ),
        AIMessage(content=""),
    ]
    out = _run(fake_llm, fake_tool)
    assert out["postings"]  # fallback gathered
    last_messages = fake_llm.seen[-1]
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "c9" for m in last_messages)
