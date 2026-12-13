import os

import pytest

pytestmark = pytest.mark.skipif(
    not all(os.getenv(k) for k in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "LLM_API_KEY")),
    reason="needs real API keys (set them in .env)",
)


@pytest.mark.integration
def test_live_fetch_returns_list():
    from talent_scout.config import get_settings
    from talent_scout.tools.adzuna import make_jobs_tool

    s = get_settings()
    tool = make_jobs_tool(s.adzuna_app_id, s.adzuna_app_key, s.adzuna_country)
    out = tool.invoke({"what": "Data Analyst", "where": "Bangalore"})
    assert isinstance(out, list)
