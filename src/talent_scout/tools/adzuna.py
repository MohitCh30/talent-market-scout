"""Adzuna jobs API as a LangChain tool."""

from __future__ import annotations

import logging
import re
import time

import requests
from langchain_core.tools import BaseTool, tool

from talent_scout.geo import ADZUNA_COUNTRIES

logger = logging.getLogger(__name__)

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"

# Local currency per Adzuna country.
COUNTRY_CURRENCY = {
    "gb": "GBP", "us": "USD", "in": "INR", "au": "AUD", "ca": "CAD", "nz": "NZD",
    "de": "EUR", "fr": "EUR", "nl": "EUR", "es": "EUR", "it": "EUR", "be": "EUR",
    "at": "EUR", "br": "BRL", "mx": "MXN", "jp": "JPY", "sg": "SGD", "za": "ZAR",
    "ch": "CHF", "pl": "PLN", "se": "SEK", "no": "NOK", "dk": "DKK",
}

_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(text: str) -> str:
    return _TAG_RE.sub(" ", text or "").strip()


def map_adzuna_result(raw: dict, country: str) -> dict:
    """Map one raw Adzuna result into JobPosting fields.

    Adzuna salaries are annualized in the local currency, so we keep the period
    as "year" unless the payload explicitly says otherwise (it usually does not).
    shortcut: salary period inferred as annual; revisit if a source returns
    hourly/monthly figures.
    """
    period = raw.get("salary_period") or "year"
    if period not in {"year", "hour", "month"}:
        period = "year"
    return {
        "id": str(raw.get("id", "")),
        "title": raw.get("title", "") or "",
        "company": (raw.get("company") or {}).get("display_name", "") or "",
        "location": (raw.get("location") or {}).get("display_name", "") or "",
        "description": _strip_html(raw.get("description", "")),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_currency": COUNTRY_CURRENCY.get(country, ""),
        "salary_period": period,
        "created": str(raw["created"]) if raw.get("created") is not None else None,
        "url": raw.get("redirect_url", "") or "",
    }


def _fetch(app_id: str, app_key: str, country: str, params: dict) -> list[dict]:
    page = params.get("page", 1)
    url = BASE_URL.format(country=country, page=page)
    query = {
        "app_id": app_id,
        "app_key": app_key,
        "content-type": "application/json",
        **{k: v for k, v in params.items() if k != "page"},
    }
    for attempt in range(3):
        try:
            resp = requests.get(url, params=query, timeout=20)
            if resp.status_code == 200:
                return resp.json().get("results", [])
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(2**attempt)
                continue
            logger.warning("Adzuna returned %s; giving up", resp.status_code)
            return []
        except requests.RequestException as exc:  # network/timeout
            # Never log the exception text: it can embed the URL with app_key.
            logger.warning("Adzuna request failed (%s); retrying", type(exc).__name__)
            time.sleep(2**attempt)
    return []


def make_jobs_tool(app_id: str, app_key: str, default_country: str) -> BaseTool:
    """Build the `search_jobs` tool bound to one Adzuna account."""

    @tool
    def search_jobs(
        what: str,
        where: str,
        max_days_old: int = 30,
        results_per_page: int = 50,
        page: int = 1,
        country: str = "",
    ) -> list[dict]:
        """Search live job postings on Adzuna.

        Use this to gather postings for a role and location. `what` is the job
        title or keywords, `where` is the location, `page` starts at 1, and
        `country` is an Adzuna country code (leave empty to use the default).
        Returns a list of postings (empty list if the API fails).
        """
        try:
            eff_country = country if country in ADZUNA_COUNTRIES else default_country
            return _fetch(
                app_id,
                app_key,
                eff_country,
                {
                    "what": what,
                    "where": where,
                    "max_days_old": max_days_old,
                    "results_per_page": results_per_page,
                    "page": page,
                },
            )
        except Exception as exc:  # never let a tool error crash the graph
            logger.error("search_jobs failed (%s)", type(exc).__name__)
            return []

    return search_jobs
