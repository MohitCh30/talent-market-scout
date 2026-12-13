"""Long-term memory: remember user preferences across runs via a LangGraph Store."""

from __future__ import annotations

from talent_scout.state import GraphState


def _value(item):
    return None if item is None else getattr(item, "value", item)


def memory_read_node(state: GraphState, store, user_id: str) -> dict:
    """Load remembered preferences (e.g. currency) into the request."""
    if store is None:
        return {}
    try:
        prefs = _value(store.get(("prefs", user_id), "profile")) or {}
    except Exception:
        return {}
    currency = prefs.get("currency")
    req = state["request"]
    if currency and not req.currency:
        return {"request": req.model_copy(update={"currency": currency})}
    return {}


def memory_write_node(state: GraphState, store, user_id: str) -> dict:
    """Persist the currency seen in this run for next time."""
    if store is None:
        return {}
    analysis = state.get("analysis")
    currency = (analysis.compensation.currency if analysis else "") or state["request"].currency or ""
    if not currency:
        return {}
    try:
        store.put(("prefs", user_id), "profile", {"currency": currency})
    except Exception:
        return {}
    return {}
