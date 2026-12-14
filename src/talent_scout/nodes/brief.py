"""Generate the final brief, with computed overrides and a rule-based fallback."""

from __future__ import annotations

from talent_scout.llm import structured_with_retry
from talent_scout.schemas import Analysis, Confidence, Insight, MarketBrief, RunNotes
from talent_scout.score import confidence_for, derive_outlook
from talent_scout.state import GraphState


def _basis_for(text: str, analysis: Analysis) -> int:
    # shortcut: support is inferred from the insight's wording, not its real
    # dimension; _override clamps it to the posting count.
    t = text.lower()
    if any(w in t for w in ("pay", "salary", "compensation", "wage")):
        return analysis.compensation.sample_size
    if "skill" in t:
        return analysis.skills[0].count if analysis.skills else 0
    return analysis.demand.posting_count


def _default_insights(analysis: Analysis) -> list[Insight]:
    out: list[Insight] = []
    count = analysis.demand.posting_count
    out.append(
        Insight(
            text=f"{count} relevant postings found.",
            confidence=confidence_for(count),
            supporting_postings=count,
        )
    )
    comp = analysis.compensation
    if comp.median is not None:
        out.append(
            Insight(
                text=f"Median pay is about {comp.median:,.0f} {comp.currency}/year "
                f"(middle 50%: {comp.p25:,.0f}-{comp.p75:,.0f}).",
                confidence=confidence_for(comp.sample_size),
                supporting_postings=comp.sample_size,
            )
        )
    if analysis.skills:
        top = analysis.skills[0]
        out.append(
            Insight(
                text=f"Most requested skill: {top.skill} ({top.count} postings).",
                confidence=confidence_for(top.count),
                supporting_postings=top.count,
            )
        )
    return out


def _summary(analysis: Analysis, plan) -> str:
    comp = analysis.compensation
    return (
        f"{analysis.demand.posting_count} postings for "
        f"{plan.titles[0] if plan else 'this role'} in "
        f"{plan.location if plan else 'this location'}; pay disclosed in "
        f"{comp.disclose_share:.0%} of them."
    )


def _fallback(analysis: Analysis, plan) -> MarketBrief:
    outlook, reason = derive_outlook(analysis)
    comp = analysis.compensation
    return MarketBrief(
        summary=_summary(analysis, plan),
        insights=_default_insights(analysis),
        recommended_title=plan.titles[0] if plan else "",
        salary_band_low=comp.p25,
        salary_band_high=comp.p75,
        top_skills=[s.skill for s in analysis.skills[:5]],
        outlook=outlook,
        outlook_reason=reason,
    )


def _override(brief: MarketBrief, analysis: Analysis, plan) -> MarketBrief:
    outlook, reason = derive_outlook(analysis)
    comp = analysis.compensation
    count = analysis.demand.posting_count
    insights: list[Insight] = []
    for ins in brief.insights:
        # Drop model prose that states figures: it can contradict the computed
        # values and we do not rewrite sentences.
        if any(ch.isdigit() for ch in ins.text):
            continue
        basis = min(_basis_for(ins.text, analysis), count)
        insights.append(
            ins.model_copy(
                update={"supporting_postings": basis, "confidence": confidence_for(basis)}
            )
        )
    insights = insights or _default_insights(analysis)
    updates = {
        # The summary is free model text; drop it if it states a figure we
        # cannot trace, and use the computed one instead.
        "summary": (
            brief.summary
            if not any(ch.isdigit() for ch in brief.summary)
            else _summary(analysis, plan)
        ),
        "outlook": outlook,
        "outlook_reason": reason,
        "salary_band_low": comp.p25,
        "salary_band_high": comp.p75,
        "top_skills": [s.skill for s in analysis.skills[:5]],
        "insights": insights,
    }
    if not brief.recommended_title and plan:
        updates["recommended_title"] = plan.titles[0]
    return brief.model_copy(update=updates)


def brief_node(state: GraphState, llm) -> dict:
    analysis = state.get("analysis") or Analysis()
    plan = state.get("search_plan")
    postings = state.get("postings", [])
    existing_assumptions = list(state.get("assumptions", []))
    new_assumptions: list[str] = []

    prompt = (
        "Write a short talent market brief for a hiring manager. Only use these "
        "computed numbers; do not invent figures.\n"
        f"Role: {plan.titles[0] if plan else 'unknown'}\n"
        f"Location: {plan.location if plan else 'unknown'}\n"
        f"Postings analysed: {len(postings)}\n"
        f"Demand: {analysis.demand.model_dump()}\n"
        f"Compensation: {analysis.compensation.model_dump()}\n"
        f"Top skills: {[s.model_dump() for s in analysis.skills[:8]]}\n"
    )
    try:
        brief = structured_with_retry(llm, MarketBrief, prompt)
    except Exception:
        brief = _fallback(analysis, plan)
        new_assumptions.append("LLM brief failed; used rule-based fallback.")

    brief = _override(brief, analysis, plan)
    questions = [q.question for q in state.get("questions", [])]
    answers = [f"{k}: {v}" for k, v in state.get("answers", {}).items()]
    to_add = [a for a in new_assumptions if a not in existing_assumptions]
    combined = list(dict.fromkeys(existing_assumptions + to_add))
    brief = brief.model_copy(
        update={
            "run_notes": RunNotes(
                questions_asked=questions,
                answers=answers,
                postings_analysed=len(postings),
                assumptions=combined,
            )
        }
    )
    return {"brief": brief, "assumptions": to_add}


def brief_to_markdown(brief: MarketBrief) -> str:
    lines = ["# Talent Market Brief", "", brief.summary, ""]
    lines.append(f"**Outlook:** {brief.outlook.value} - {brief.outlook_reason}")
    lines.append("")
    lines.append(f"**Suggested title:** {brief.recommended_title}")
    if brief.salary_band_low is not None:
        lines.append(
            f"**Suggested salary band:** {brief.salary_band_low:,.0f} - "
            f"{brief.salary_band_high:,.0f}"
        )
    lines.append(f"**Top skills:** {', '.join(brief.top_skills)}")
    lines.append("")
    lines.append("## Insights")
    for ins in brief.insights:
        lines.append(
            f"- {ins.text} _(confidence: {ins.confidence.value}, "
            f"{ins.supporting_postings} postings)_"
        )
    notes = brief.run_notes
    lines += ["", "## Run notes", f"- Postings analysed: {notes.postings_analysed}"]
    if notes.questions_asked:
        lines.append(f"- Questions asked: {'; '.join(notes.questions_asked)}")
    if notes.assumptions:
        lines.append(f"- Assumptions: {'; '.join(notes.assumptions)}")
    return "\n".join(lines) + "\n"
