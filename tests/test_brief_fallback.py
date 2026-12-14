from talent_scout.nodes.brief import brief_node
from talent_scout.schemas import (
    Analysis,
    CompensationSummary,
    Confidence,
    DemandSummary,
    Insight,
    MarketBrief,
    Outlook,
    SearchPlan,
    SkillCount,
)


def _analysis():
    return Analysis(
        demand=DemandSummary(posting_count=50, recent_share=0.5, top_employers=[("Acme", 5)]),
        compensation=CompensationSummary(
            median=1_000_000,
            p25=800_000,
            p75=1_200_000,
            currency="INR",
            period="year",
            disclose_share=0.8,
            sample_size=10,
        ),
        skills=[SkillCount(skill="SQL", count=30)],
    )


def _state(analysis, n=5):
    return {
        "analysis": analysis,
        "search_plan": SearchPlan(titles=["Data Analyst"], location="Bangalore", country="in"),
        "postings": [object()] * n,
        "assumptions": [],
    }


def _model_brief():
    return MarketBrief(
        summary="s",
        insights=[Insight(text="Median pay looks low", confidence=Confidence.HIGH, supporting_postings=1)],
        recommended_title="x",
        salary_band_low=999,
        salary_band_high=999,
        top_skills=["WRONG"],
        outlook=Outlook.FAVOURABLE,
        outlook_reason="r",
    )


def test_overrides_model_numbers(fake_llm):
    fake_llm.structured_responses[MarketBrief] = _model_brief()
    out = brief_node(_state(_analysis()), fake_llm)["brief"]
    assert out.salary_band_low == 800_000
    assert out.top_skills == ["SQL"]
    assert out.outlook is Outlook.COMPETITIVE
    assert out.insights[0].supporting_postings == 10
    assert out.insights[0].confidence is Confidence.MEDIUM


def test_falls_back_on_malformed(fake_llm):
    fake_llm.structured_responses[MarketBrief] = [ValueError("bad"), ValueError("bad")]
    res = brief_node(_state(_analysis()), fake_llm)
    assert res["brief"].insights
    assert any("fallback" in a for a in res["brief"].run_notes.assumptions)


def test_zero_postings_still_valid(fake_llm):
    out = brief_node(_state(Analysis(), n=0), fake_llm)["brief"]
    assert out.outlook is Outlook.HARD_TO_FILL


def test_numeric_summary_is_replaced(fake_llm):
    brief = _model_brief().model_copy(update={"summary": "Median pay is 500000 INR"})
    fake_llm.structured_responses[MarketBrief] = brief
    out = brief_node(_state(_analysis()), fake_llm)["brief"]
    assert "500000" not in out.summary
    assert "50 postings" in out.summary


def test_numeric_model_insight_is_replaced(fake_llm):
    brief = _model_brief().model_copy(
        update={
            "insights": [
                Insight(text="Median salary is 500000", confidence=Confidence.HIGH, supporting_postings=1)
            ]
        }
    )
    fake_llm.structured_responses[MarketBrief] = brief
    out = brief_node(_state(_analysis()), fake_llm)["brief"]
    assert all("500000" not in i.text for i in out.insights)
    assert out.insights  # defaults used


def test_run_notes_assumptions_deduped(fake_llm):
    fake_llm.structured_responses[MarketBrief] = _model_brief()
    state = _state(_analysis())
    state["assumptions"] = ["dup", "dup"]
    out = brief_node(state, fake_llm)["brief"]
    assert out.run_notes.assumptions.count("dup") == 1
