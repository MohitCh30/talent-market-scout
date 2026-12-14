"""Pure functions: salary normalization, compensation summary, dedupe, skills."""

from __future__ import annotations

import statistics

from talent_scout.schemas import CompensationSummary, JobPosting, SkillCount

# Annualization factors. 2080 = 40 hours * 52 weeks.
_PERIOD_FACTOR = {"hour": 2080.0, "month": 12.0, "year": 1.0, "unknown": 1.0}


def normalize_salary(amount: float | None, period: str) -> float | None:
    """Annualize one salary figure."""
    if amount is None:
        return None
    return amount * _PERIOD_FACTOR.get(period, 1.0)


def _midpoint(p: JobPosting) -> float | None:
    lo, hi = p.salary_min, p.salary_max
    if lo is not None and hi is not None:
        raw = (lo + hi) / 2
    elif lo is not None:
        raw = lo
    elif hi is not None:
        raw = hi
    else:
        return None
    return normalize_salary(raw, p.salary_period)


def summarize_compensation(
    postings: list[JobPosting], preferred_currency: str | None = None
) -> CompensationSummary:
    """Summarize pay in the dominant currency, disclosing any others.

    Mixing currencies into one median would be meaningless, so we summarize
    the currency with the most postings (or the remembered preference, if it
    appears) and report the rest as excluded.
    """
    total = len(postings)
    by_currency: dict[str, list[float]] = {}
    for p in postings:
        mid = _midpoint(p)
        if mid is None or mid <= 0:
            continue
        by_currency.setdefault(p.salary_currency or "?", []).append(mid)

    with_pay = sum(len(v) for v in by_currency.values())
    disclose_share = (with_pay / total) if total else 0.0
    if not by_currency:
        return CompensationSummary(disclose_share=disclose_share, period="year")

    dominant = (
        preferred_currency
        if preferred_currency in by_currency
        else max(by_currency, key=lambda c: len(by_currency[c]))
    )
    values = sorted(by_currency[dominant])
    median = statistics.median(values)
    if len(values) >= 4:
        p25, _, p75 = statistics.quantiles(values, n=4)
    else:
        p25, p75 = values[0], values[-1]
    excluded = {c: len(v) for c, v in by_currency.items() if c != dominant}
    return CompensationSummary(
        median=median,
        p25=p25,
        p75=p75,
        currency=dominant,
        period="year",
        disclose_share=disclose_share,
        sample_size=len(values),
        excluded_currencies=excluded,
    )


def dedupe_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Drop exact duplicates only (same id, or same non-empty url).

    Distinct openings at the same company/title/location are kept.
    """
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    out: list[JobPosting] = []
    for p in postings:
        if p.id and p.id in seen_ids:
            continue
        if p.url and p.url in seen_urls:
            continue
        if p.id:
            seen_ids.add(p.id)
        if p.url:
            seen_urls.add(p.url)
        out.append(p)
    return out


SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "py": "Python",
    "python": "Python",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "sql": "SQL",
    "aws": "AWS",
    "react": "React",
    "reactjs": "React",
}


def canonicalize_skills(raw_counts: dict[str, int]) -> list[SkillCount]:
    """Merge spelling variants and sort by count.

    raw_counts is expected to already be one count per posting per skill.
    """
    merged: dict[str, int] = {}
    variants: dict[str, set[str]] = {}
    for raw, count in raw_counts.items():
        key = raw.strip().lower()
        canonical = SKILL_ALIASES.get(key, raw.strip())
        merged[canonical] = merged.get(canonical, 0) + count
        variants.setdefault(canonical, set()).add(raw.strip())
    out = [
        SkillCount(skill=s, count=c, variants=sorted(variants[s]))
        for s, c in merged.items()
    ]
    out.sort(key=lambda s: (-s.count, s.skill))
    return out
