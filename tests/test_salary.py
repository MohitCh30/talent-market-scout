from talent_scout.normalize import normalize_salary, summarize_compensation
from talent_scout.schemas import JobPosting


def _p(smin, smax, period="year", cur="INR"):
    return JobPosting(
        id="x",
        title="t",
        company="c",
        location="l",
        description="d",
        salary_min=smin,
        salary_max=smax,
        salary_currency=cur,
        salary_period=period,
        created=None,
        url="u",
    )


def test_hourly_is_annualized():
    assert normalize_salary(50, "hour") == 104000.0


def test_mixed_units_do_not_corrupt_median():
    ps = [_p(1000000, 1200000), _p(500, 600, period="hour")]  # 500/hr ~ 1.04M/yr
    s = summarize_compensation(ps)
    assert s.median is not None and 1_000_000 <= s.median <= 1_200_000


def test_mixed_currency_summarizes_dominant_and_discloses_rest():
    ps = [_p(1000000, 1200000), _p(1000000, 1200000), _p(100000, 120000, cur="USD")]
    s = summarize_compensation(ps)
    assert s.currency == "INR" and s.excluded_currencies == {"USD": 1}


def test_preferred_currency_wins_when_present():
    ps = [_p(1000, 1200, cur="USD"), _p(1000, 1200, cur="USD"), _p(100000, 120000)]
    assert summarize_compensation(ps).currency == "USD"
    assert summarize_compensation(ps, preferred_currency="INR").currency == "INR"


def test_disclose_share():
    ps = [_p(100, 200), _p(None, None)]
    assert summarize_compensation(ps).disclose_share == 0.5


def test_no_salary_yields_none_summary():
    s = summarize_compensation([_p(None, None)])
    assert s.median is None and s.sample_size == 0
