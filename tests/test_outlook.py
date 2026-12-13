from talent_scout.schemas import Analysis, CompensationSummary, DemandSummary, Outlook
from talent_scout.score import derive_outlook


def _a(count, disclose, median):
    return Analysis(
        demand=DemandSummary(posting_count=count),
        compensation=CompensationSummary(disclose_share=disclose, median=median),
    )


def test_hard_to_fill_when_scarce():
    outlook, reason = derive_outlook(_a(5, 0.1, None))
    assert outlook is Outlook.HARD_TO_FILL and reason


def test_favourable_when_plentiful():
    outlook, _ = derive_outlook(_a(80, 0.6, 100))
    assert outlook is Outlook.FAVOURABLE


def test_competitive_otherwise():
    outlook, _ = derive_outlook(_a(30, 0.4, 100))
    assert outlook is Outlook.COMPETITIVE
