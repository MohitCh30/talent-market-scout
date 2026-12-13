from talent_scout.schemas import (
    Confidence,
    HiringRequest,
    Insight,
    MarketBrief,
    Outlook,
    RunNotes,
)


def test_hiring_request_defaults():
    req = HiringRequest(role="Data Analyst", location="Bangalore")
    assert req.seniority is None and req.remote is None


def test_market_brief_roundtrips_json():
    brief = MarketBrief(
        summary="s",
        insights=[Insight(text="t", confidence=Confidence.HIGH, supporting_postings=5)],
        recommended_title="Data Analyst",
        salary_band_low=1,
        salary_band_high=2,
        top_skills=["SQL"],
        outlook=Outlook.COMPETITIVE,
        outlook_reason="r",
        run_notes=RunNotes(
            questions_asked=[], answers=[], postings_analysed=5, assumptions=[]
        ),
    )
    assert MarketBrief.model_validate_json(brief.model_dump_json()).outlook is Outlook.COMPETITIVE
