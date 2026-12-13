from langgraph.store.memory import InMemoryStore

from talent_scout.graph import build_graph
from talent_scout.nodes.memory import memory_read_node, memory_write_node
from talent_scout.schemas import Analysis, CompensationSummary, HiringRequest


def _state(request, analysis=None):
    state = {"request": request}
    if analysis is not None:
        state["analysis"] = analysis
    return state


def test_write_then_read_roundtrip():
    store = InMemoryStore()
    memory_write_node(
        _state(HiringRequest(role="Data Analyst", location="Bangalore"), Analysis(compensation=CompensationSummary(currency="INR"))),
        store,
        "u1",
    )
    out = memory_read_node(_state(HiringRequest(role="x", location="y")), store, "u1")
    assert out["request"].currency == "INR"


def test_no_store_is_noop():
    req = HiringRequest(role="x", location="y")
    assert memory_read_node(_state(req), None, "u") == {}
    assert memory_write_node(_state(req), None, "u") == {}


def test_graph_remembers_currency_across_runs(fake_llm, fake_tool):
    store = InMemoryStore()
    graph = build_graph(fake_llm, fake_tool, store=store, user_id="u1")
    graph.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}})
    second = graph.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}})
    assert second["request"].currency == "INR"
