"""Settings from the environment and shared constants.

Secrets are read from the environment only (optionally via a local .env that is
git-ignored). Nothing secret is ever stored or logged here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# Tunable thresholds (see docs/writeup.md for the justification).
HIGH_MIN = 20  # supporting postings needed for a High-confidence insight
MEDIUM_MIN = 8  # supporting postings needed for a Medium-confidence insight
BATCH_SIZE = 40  # postings per analysed batch
MAX_RETRIES = 2  # broaden-the-search attempts
TARGET_POSTINGS = 120  # what a "good" search aims to gather
MIN_POSTINGS = 10  # enough to analyse without broadening


@dataclass(frozen=True)
class Settings:
    adzuna_app_id: str | None
    adzuna_app_key: str | None
    adzuna_country: str
    llm_provider: str | None
    llm_model: str | None
    llm_api_key: str | None
    require_plan_approval: bool


def get_settings() -> Settings:
    return Settings(
        adzuna_app_id=os.getenv("ADZUNA_APP_ID"),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY"),
        adzuna_country=os.getenv("ADZUNA_COUNTRY", "in"),
        llm_provider=os.getenv("LLM_PROVIDER"),
        llm_model=os.getenv("LLM_MODEL"),
        llm_api_key=os.getenv("LLM_API_KEY"),
        require_plan_approval=os.getenv("REQUIRE_PLAN_APPROVAL", "false").lower() == "true",
    )
