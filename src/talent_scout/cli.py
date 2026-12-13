"""Command-line runner that handles the pause/resume loop."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import typer
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from talent_scout.nodes.brief import brief_to_markdown
from talent_scout.schemas import HiringRequest, MarketBrief

app = typer.Typer(add_completion=False)


def _interrupt_value(result: dict):
    intr = result.get("__interrupt__")
    if not intr:
        return None
    first = intr[0]
    return getattr(first, "value", first)


def run_once(
    role: str,
    location: str,
    llm,
    jobs_tool,
    answers: dict | None = None,
    out: str | None = None,
) -> MarketBrief:
    """Drive the graph to a brief, answering any pauses (from `answers` or a prompt)."""
    from talent_scout.graph import build_graph

    graph = build_graph(llm, jobs_tool, checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 4}
    result = graph.invoke(
        {"request": HiringRequest(role=role, location=location)}, config=cfg
    )
    pending = dict(answers or {})
    while "__interrupt__" in result:
        payload = _interrupt_value(result) or {}
        if "plan" in payload and "questions" not in payload:
            typer.echo(json.dumps(payload["plan"], indent=2))
            approved = typer.confirm("Approve this search plan?", default=True)
            resume: dict = {"approved": approved}
            if not approved:
                titles = typer.prompt(
                    "Titles (comma separated)",
                    default=",".join(payload["plan"].get("titles", [])),
                )
                resume["plan"] = {
                    **payload["plan"],
                    "titles": [t.strip() for t in titles.split(",") if t.strip()],
                }
            result = graph.invoke(Command(resume=resume), config=cfg)
            continue
        resumed: dict[str, str] = {}
        for q in payload.get("questions", []):
            field = q.get("field", "")
            if field in pending:
                resumed[field] = pending.pop(field)
            else:
                resumed[field] = typer.prompt(q.get("question", field))
        result = graph.invoke(Command(resume=resumed), config=cfg)

    brief: MarketBrief = result["brief"]
    if out:
        d = Path(out)
        d.mkdir(parents=True, exist_ok=True)
        (d / "brief.json").write_text(brief.model_dump_json(indent=2))
        (d / "brief.md").write_text(brief_to_markdown(brief))
        questions = result.get("questions", [])
        (d / "questions.md").write_text(
            "\n".join(f"- {q.question}" for q in questions) + "\n"
            if questions
            else "No clarifying questions asked.\n"
        )
    return brief


@app.command()
def cli(
    role: str = typer.Option("Data Analyst", "--role"),
    location: str = typer.Option("Bangalore", "--location"),
    out: str = typer.Option("", "--out"),
) -> None:
    """Run the Talent Market Scout Agent for one hiring request."""
    from talent_scout.config import get_settings
    from talent_scout.llm import get_llm
    from talent_scout.tools.adzuna import make_jobs_tool

    s = get_settings()
    if not (s.adzuna_app_id and s.adzuna_app_key):
        raise typer.BadParameter("Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env")
    llm = get_llm()
    tool = make_jobs_tool(s.adzuna_app_id, s.adzuna_app_key, s.adzuna_country)
    brief = run_once(role, location, llm, tool, out=out or None)
    typer.echo(brief_to_markdown(brief))


if __name__ == "__main__":
    app()
