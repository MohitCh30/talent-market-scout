from talent_scout.normalize import dedupe_postings
from talent_scout.schemas import JobPosting


def _p(i, url="u", title="Data Analyst", company="Acme", loc="BLR"):
    return JobPosting(
        id=i,
        title=title,
        company=company,
        location=loc,
        description="d",
        salary_min=None,
        salary_max=None,
        salary_currency="INR",
        salary_period="unknown",
        created=None,
        url=url,
    )


def test_dedupe_exact_only():
    ps = [_p("1", url="a"), _p("1", url="a"), _p("2", url="b", title="data analyst")]
    assert len(dedupe_postings(ps)) == 2  # distinct openings kept


def test_dedupe_same_url():
    ps = [_p("1", url="x"), _p("2", url="x")]
    assert len(dedupe_postings(ps)) == 1
