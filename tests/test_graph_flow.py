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
