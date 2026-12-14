"""Minimal Streamlit UI that handles the interrupt/resume pause.

Run with:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from talent_scout.config import get_settings
from talent_scout.graph import build_graph
from talent_scout.llm import get_llm
from talent_scout.nodes.brief import brief_to_markdown
from talent_scout.schemas import HiringRequest
from talent_scout.tools.adzuna import make_jobs_tool


def _load_secrets() -> None:
    """Expose Streamlit Cloud secrets as env vars (a local .env still works)."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, str):
                os.environ.setdefault(key, value)
    except Exception:
        pass


_load_secrets()

st.set_page_config(page_title="Talent Market Scout", layout="centered")
st.title("Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief.")

role = st.text_input("Role", "Data Analyst")
location = st.text_input("Location", "Bangalore")


def _start(role: str, location: str) -> None:
    s = get_settings()
    if not (s.adzuna_app_id and s.adzuna_app_key):
        raise ValueError("Set ADZUNA_APP_ID and ADZUNA_APP_KEY (env or Streamlit secrets)")
    graph = build_graph(
        get_llm(), make_jobs_tool(s.adzuna_app_id, s.adzuna_app_key, s.adzuna_country),
        checkpointer=MemorySaver(),
    )
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 4}
    st.session_state.graph = graph
    st.session_state.cfg = cfg
    st.session_state.result = graph.invoke(
        {"request": HiringRequest(role=role, location=location)}, config=cfg
    )


def _pending(result: dict):
    intr = result.get("__interrupt__")
    if not intr:
        return None
    return getattr(intr[0], "value", intr[0])


if st.button("Run"):
    with st.spinner("Searching Adzuna and analysing postings with the live model..."):
        try:
            _start(role, location)
        except Exception as exc:  # missing keys, provider package, etc.
            st.error(f"Could not start: {type(exc).__name__}: {exc}")

result = st.session_state.get("result")
if result:
    payload = _pending(result)
    if payload is not None:
        st.subheader("The agent needs a little more info")
        if "plan" in payload and "questions" not in payload:
            st.json(payload["plan"])
            titles = st.text_input(
                "Titles (comma separated)", value=", ".join(payload["plan"].get("titles", []))
            )
            if st.button("Approve plan"):
                st.session_state.result = st.session_state.graph.invoke(
                    Command(resume={"approved": True}), config=st.session_state.cfg
                )
                st.rerun()
            if st.button("Save edited plan"):
                plan = {
                    **payload["plan"],
                    "titles": [t.strip() for t in titles.split(",") if t.strip()],
                }
                st.session_state.result = st.session_state.graph.invoke(
                    Command(resume={"approved": False, "plan": plan}),
                    config=st.session_state.cfg,
                )
                st.rerun()
        else:
            with st.form("clarify"):
                answers = {
                    q["field"]: st.text_input(q["question"], key=q["field"])
                    for q in payload.get("questions", [])
                }
                if st.form_submit_button("Resume"):
                    st.session_state.result = st.session_state.graph.invoke(
                        Command(resume=answers), config=st.session_state.cfg
                    )
                    st.rerun()
    elif result.get("brief"):
        st.markdown(brief_to_markdown(result["brief"]))
        with st.expander("Brief JSON"):
            st.json(result["brief"].model_dump(mode="json"))
