from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from talent_scout.graph import build_graph


def test_ambiguous_request_pauses_then_resumes(fake_llm, fake_tool):
    graph = build_graph(fake_llm, fake_tool, checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "abc"}}
    first = graph.invoke({"request": {"role": "Engineer", "location": "Texas"}}, config=cfg)
    assert "__interrupt__" in first
    resumed = graph.invoke(
        Command(resume={"role": "Software Engineer", "location": "Austin, Texas", "seniority": "senior"}),
        config=cfg,
    )
    assert resumed["request"].location == "Austin, Texas"


def test_clear_request_skips_pause(fake_llm, fake_tool):
    graph = build_graph(fake_llm, fake_tool, checkpointer=MemorySaver())
    out = graph.invoke(
        {"request": {"role": "Data Analyst", "location": "Bangalore"}},
        config={"configurable": {"thread_id": "x"}},
    )
    assert "__interrupt__" not in out


def test_vague_answer_reasks_once_then_proceeds(fake_llm, fake_tool):
    graph = build_graph(fake_llm, fake_tool, checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "vague"}}
    graph.invoke({"request": {"role": "Engineer", "location": "Texas"}}, config=cfg)
    second = graph.invoke(Command(resume={"role": "idk", "location": "idk"}), config=cfg)
    assert "__interrupt__" in second  # re-asked
    third = graph.invoke(
        Command(resume={"role": "Software Engineer", "location": "Austin, Texas"}), config=cfg
    )
    assert third["request"].role == "Software Engineer"
    asked = [q.question for q in third["questions"]]
    assert any("What kind of Engineer" in q for q in asked)
    assert any("Please be specific" in q for q in asked)
