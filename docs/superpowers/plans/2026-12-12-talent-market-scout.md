# Talent Market Scout Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed talent market brief (volume, pay, skills, hiring outlook) using real job postings.

**Architecture:** A single `StateGraph` over a typed state. Nodes: intake (normalize + infer country) → clarify-check → (interrupt for questions) → plan search → (optional plan approval) → fetch postings (tool-calling loop) → sufficiency check → (broaden, max 2, actually changing the query) → parallel batch analysis (`Send`) → merge → write brief (Pydantic structured output, computed numbers override the model). A `MemorySaver` checkpointer makes each `interrupt()` pause resumable with `Command(resume=...)` on the same thread. Every external dependency (LLM, jobs tool) is injected into `build_graph()` so the graph is testable with fakes.

**Tech Stack:** Python 3.11+, LangGraph, LangChain (`langchain-core`, `langchain`), Adzuna Jobs API, Pydantic v2, Typer (CLI), pytest. Optional: Streamlit web UI, a deployment target.

**Spec:** `Joveo_Talent_Agent_Assessment.pdf` (local only, never committed). Distilled requirements live in **Global Constraints** below.

---

## Global Constraints

- Python is strongly preferred; LangGraph and LangChain are required. Every component must be explainable.
- Graph MUST be a LangGraph `StateGraph` with a typed state schema.
- Step-2 pause MUST use `interrupt()` and resume with `Command(resume=...)`.
- A checkpointer (`MemorySaver` is fine) so a paused run resumes on the same thread.
- Conditional edges for both routing decisions: clarify-or-skip, enough-postings-or-fetch-again.
- Jobs API exposed as a LangChain `@tool` bound to the model.
- The brief MUST be produced through Pydantic models, not parsed from free text.
- API keys only in `.env`; `.env.example` committed; no secrets anywhere in the repo.
- Do NOT commit the assessment PDF. GitHub repo must be public.
- Do NOT use an off-the-shelf labour-market/salary product as the core.
- Batching: if postings > 200, split into batches, then merge.
- Salary in ONE currency and period; disclose share of postings that disclose pay.
- Skills counted once per posting; merge spelling variants (Postgres/PostgreSQL).
- Confidence tags High/Medium/Low per insight, thresholds set and justified.
- Hiring outlook is exactly one of Favourable / Competitive / Hard to fill, with a one-line reason.
- Broadening retries: at most 2, then continue with what we have and say so in the brief.
- Adzuna only covers some countries. The country code must be correct, or the fetch returns nothing.

---

## Timebox and Cut Line (3 days)

- **Day 1:** Tasks 1–9 (scaffold → graph skeleton with real fetch). End of day 1 you can fetch postings and route.
- **Day 2:** Tasks 10–15 (clarify pause, batch analysis, brief, CLI, integration test). End of day 2 the core is complete and runs end to end.
- **Day 3:** Tasks 16–17 (rehearsal, samples), 21 (README/write-up/demo). Only then optional Tasks 13 (plan pause), 18 (UI), 19 (deploy), 20 (memory).
- **Drop order if behind:** deploy → memory → UI → plan-approval pause. Never drop samples, write-up, or the clarify pause.
- Working core with fewer extras scores better than many unfinished features (per the brief).

---

## Review Focus

These are the failure modes the spec implies but that no happy-path test covers. Each gets a test in the task that owns the code.

1. Salary given hourly (or monthly) mixed with annual postings → normalize before median; a raw median of mixed units is silently wrong. (Task 4)
2. Postings in more than one currency → a single median is meaningless; summarize the dominant currency and disclose the rest. (Task 4)
3. Adzuna returns 429/timeout mid-fetch → retry/backoff and never crash the graph. (Task 6)
4. Location maps to the wrong country → Adzuna returns nothing; infer country or ask. (Task 9)
5. Vague answer to a clarifying question ("idk", "") → re-ask once, then proceed with documented assumptions. (Task 10)
6. `interrupt()` re-runs the node on resume → keep pre-interrupt code pure; no double side effects. (Task 10)
8. Broadening that does not change the query → wasted retries returning the same postings. (Task 9)
9. Batch results accumulating across a retry/resume → inflated counts. (Task 11)
10. LLM returns malformed structured output → retry once with a repair prompt, then fall back; never emit a half-parsed brief. (Task 12)
11. Zero postings for a niche role/location → still produce a valid brief with Low-confidence insights and an explained outlook, not an exception. (Task 12)

---

## File Structure

```
joveo-talent-scout/
  pyproject.toml                 # deps + package metadata + pytest markers
  requirements.txt               # pinned runtime deps (mirror of pyproject)
  .env.example                   # ADZUNA_APP_ID, ADZUNA_APP_KEY, ADZUNA_COUNTRY, LLM_PROVIDER, LLM_MODEL, LLM_API_KEY
  .gitignore                     # .env, __pycache__, *.pdf (assessment), .venv, samples tmp
  README.md                      # what, setup, run, known limitations
  Makefile                       # install, test, run, lint, samples
  src/talent_scout/
    __init__.py
    config.py                    # Settings (env loading), constants (thresholds, batch size), ADZUNA_COUNTRIES
    schemas.py                   # ALL Pydantic models (request, plan, posting, analysis, brief)
    state.py                     # GraphState TypedDict + reducers (dict merge for batches)
    llm.py                       # get_llm(), structured(model, Schema)
    geo.py                       # infer_country(location) -> str | None ; ADZUNA_COUNTRIES
    normalize.py                 # salary, compensation summary, dedupe, skill canonicalization
    score.py                     # confidence_for(), derive_outlook()
    tools/
      __init__.py
      adzuna.py                  # search_jobs @tool + Adzuna client + mapping
    nodes/
      __init__.py
      intake.py                  # normalize request + country inference
      clarify.py                 # decide if clear; interrupt with questions
      plan.py                    # build SearchPlan + optional approve gate
      fetch.py                   # tool-calling loop; dedupe
      broaden.py                 # widen the search plan and retry
      sufficiency.py             # enough? broaden or analyze
      analyze.py                 # batch LLM analysis (Send fan-out) + merge
      brief.py                   # structured brief + retry/fallback + computed overrides
    graph.py                     # build_graph(llm, jobs_tool, checkpointer)
    cli.py                       # Typer app; handles pause/resume interactively
    web.py                       # optional Streamlit UI
  tests/
    conftest.py                  # fixtures: sample postings, FakeStructuredLLM, fake tool
    test_schemas.py
    test_state.py
    test_salary.py
    test_dedupe.py
    test_skills.py
    test_geo.py
    test_adzuna.py
    test_llm.py
    test_sufficiency.py
    test_confidence.py
    test_outlook.py
    test_graph_flow.py
    test_pause_resume.py
    test_batch_merge.py
    test_brief_fallback.py
    test_cli.py
    test_integration.py          # marked integration; skipped without keys
    fixtures/postings.json
  samples/
    clear_request/     brief.json, brief.md, questions.md
    ambiguous_request/ brief.json, brief.md, questions.md
  docs/
    writeup.md                   # 1-page write-up
    demo-script.md               # 2-3 min walkthrough script
```

---

### Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`, `requirements.txt`, `.env.example`, `.gitignore`, `README.md` (stub), `Makefile`, `src/talent_scout/__init__.py`, `tests/conftest.py` (empty stub).

**Interfaces:**
- Produces: an installable package `talent_scout` and a working `pytest` entry point.

- [ ] **Step 1: Initialize git and ignore secrets + the assessment PDF**

```bash
git init
printf '.env\n*.pdf\n__pycache__/\n.venv/\n.pytest_cache/\n*.egg-info/\ndist/\nbuild/\n' > .gitignore
git add .gitignore && git commit -m "chore: init repo with gitignore"
```

- [ ] **Step 2: Create `pyproject.toml`**

Declare `[project] name = "talent-scout"`, `requires-python = ">=3.11"`, dependencies: `langgraph`, `langchain`, `langchain-core`, `pydantic>=2`, `python-dotenv`, `typer`, `requests`. Dev extra: `pytest`, `pytest-mock`, `ruff`, `streamlit`. Add `[tool.pytest.ini_options] testpaths = ["tests"]` and `markers = ["integration: needs real API keys"]`.

- [ ] **Step 3: Create `.env.example`**

```
ADZUNA_APP_ID=your_app_id
ADZUNA_APP_KEY=your_app_key
ADZUNA_COUNTRY=in
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-5
LLM_API_KEY=your_key
```

- [ ] **Step 4: Create `Makefile` targets** `install` (`pip install -e ".[dev]"`), `test` (`pytest -q -m "not integration"`), `test-all` (`pytest -q`), `run` (`python -m talent_scout.cli`), `lint` (`ruff check .`).

- [ ] **Step 5: Verify install and empty test run**

Run: `pip install -e ".[dev]" && pytest -q -m "not integration"`
Expected: `no tests ran` (exit code 5); import of `talent_scout` succeeds.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml requirements.txt .env.example README.md Makefile src tests
git commit -m "chore: scaffold package, tooling and env template"
```

---

### Task 2: Pydantic schemas

**Files:**
- Create: `src/talent_scout/schemas.py`
- Test: `tests/test_schemas.py`

**Interfaces:**
- Produces (used by every later task):
  - `HiringRequest(role: str, location: str, seniority: str | None = None, remote: bool | None = None, currency: str | None = None, details: str | None = None)`
  - `ClarifyingQuestion(question: str, field: str, options: list[str] | None = None)`
  - `SearchPlan(titles: list[str], location: str, country: str, max_days_old: int, target_count: int)`
  - `JobPosting(id: str, title: str, company: str, location: str, description: str, salary_min: float | None, salary_max: float | None, salary_currency: str, salary_period: Literal["year","hour","month","unknown"], created: str | None, url: str)`
  - `SkillCount(skill: str, count: int, variants: list[str])`
  - `CompensationSummary(median: float | None, p25: float | None, p75: float | None, currency: str, period: str, disclose_share: float, sample_size: int, excluded_currencies: dict[str,int] = {})`
  - `DemandSummary(posting_count: int, recent_share: float, top_employers: list[tuple[str,int]])`
  - `Analysis(demand: DemandSummary, compensation: CompensationSummary, skills: list[SkillCount])`
  - `Confidence(str, Enum)` = HIGH/MEDIUM/LOW
  - `Outlook(str, Enum)` = FAVOURABLE/COMPETITIVE/HARD_TO_FILL
  - `Insight(text: str, confidence: Confidence, supporting_postings: int)`
  - `MarketBrief(summary: str, insights: list[Insight], recommended_title: str, salary_band_low: float|None, salary_band_high: float|None, top_skills: list[str], outlook: Outlook, outlook_reason: str, run_notes: RunNotes)`
  - `RunNotes(questions_asked: list[str], answers: list[str], postings_analysed: int, assumptions: list[str])`

- [ ] **Step 1: Write failing test**

```python
# tests/test_schemas.py
from talent_scout.schemas import HiringRequest, MarketBrief, Outlook, Confidence, Insight, RunNotes

def test_hiring_request_defaults():
    req = HiringRequest(role="Data Analyst", location="Bangalore")
    assert req.seniority is None and req.remote is None

def test_market_brief_roundtrips_json():
    brief = MarketBrief(
        summary="s", insights=[Insight(text="t", confidence=Confidence.HIGH, supporting_postings=5)],
        recommended_title="Data Analyst", salary_band_low=1, salary_band_high=2,
        top_skills=["SQL"], outlook=Outlook.COMPETITIVE, outlook_reason="r",
        run_notes=RunNotes(questions_asked=[], answers=[], postings_analysed=5, assumptions=[]),
    )
    assert MarketBrief.model_validate_json(brief.model_dump_json()).outlook is Outlook.COMPETITIVE
```

- [ ] **Step 2: Run test, expect failure** `pytest tests/test_schemas.py -q` → ImportError.

- [ ] **Step 3: Implement `schemas.py`** with the models above (`model_config = ConfigDict(extra="ignore")` on each). `Outlook` values serialize as `"Favourable"`, `"Competitive"`, `"Hard to fill"` (display labels; store the enum member for logic). Document each field with a one-line docstring.

- [ ] **Step 4: Run test, expect pass** `pytest tests/test_schemas.py -q`.

- [ ] **Step 5: Commit** `git commit -m "feat: pydantic schemas for state and brief"`.

---

### Task 3: State schema + reducers

**Files:**
- Create: `src/talent_scout/state.py`
- Test: `tests/test_state.py`

**Interfaces:**
- Produces: `GraphState` (`TypedDict`, `total=False`) fields:
  `request: HiringRequest`, `questions: list[ClarifyingQuestion]`, `answers: dict[str,str]`, `search_plan: SearchPlan`, `postings: list[JobPosting]`, `raw_counts: int`, `retries: int`, `analysis: Analysis`, `batch_analyses: Annotated[dict[str, Analysis], merge_dict]`, `brief: MarketBrief`, `assumptions: Annotated[list[str], operator.add]`, `error: str | None`.
- `merge_dict(old, new)` returns `{**old, **new}` so a batch keyed by index OVERWRITES on re-entry instead of appending duplicates. `assumptions` uses `operator.add` to accumulate.

- [ ] **Step 1: Write failing test** asserting `GraphState.__annotations__["batch_analyses"]` is `Annotated` whose metadata contains `merge_dict`, that `merge_dict({"0": a}, {"0": b}) == {"0": b}`, and that `postings` defaults absent (`total=False`).

- [ ] **Step 2: Run, expect fail.**

- [ ] **Step 3: Implement `state.py`** with `from typing import Annotated, TypedDict` and `import operator`; define `merge_dict` here and export it.

- [ ] **Step 4: Run, expect pass.**

- [ ] **Step 5: Commit** `git commit -m "feat: typed graph state with dict merge reducer"`.

---

### Task 4: Salary normalization + compensation summary

**Files:**
- Create: `src/talent_scout/normalize.py` (salary + dedupe + skills; pure functions)
- Test: `tests/test_salary.py`

**Interfaces:**
- Produces:
  - `normalize_salary(amount: float | None, period: str, currency: str) -> tuple[float | None, str]` → amount annualized (hour→×2080, month→×12, year→×1) and the currency.
  - `summarize_compensation(postings: list[JobPosting]) -> CompensationSummary`: group annualized midpoints (`(min+max)/2` or the one present) BY CURRENCY; summarize only the currency with the most postings (dominant); put the other currencies' counts in `excluded_currencies`. `disclose_share = postings_with_pay / total` (all postings), `sample_size = postings_with_pay in the dominant currency`.

- [ ] **Step 1: Write failing tests (covers Review Focus #1, #2)**

```python
# tests/test_salary.py
from talent_scout.schemas import JobPosting
from talent_scout.normalize import normalize_salary, summarize_compensation

def _p(smin, smax, period="year", cur="INR"):
    return JobPosting(id="x", title="t", company="c", location="l", description="d",
        salary_min=smin, salary_max=smax, salary_currency=cur, salary_period=period,
        created=None, url="u")

def test_hourly_is_annualized():
    assert normalize_salary(50, "hour", "USD") == (104000.0, "USD")

def test_mixed_units_do_not_corrupt_median():
    ps = [_p(1000000, 1200000), _p(500, 600, period="hour")]  # 500/hr ≈ 1.04M/yr
    s = summarize_compensation(ps)
    assert s.median is not None and 1_000_000 <= s.median <= 1_100_000

def test_mixed_currency_summarizes_dominant_and_discloses_rest():
    ps = [_p(1000000, 1200000), _p(1000000, 1200000), _p(100000, 120000, cur="USD")]
    s = summarize_compensation(ps)
    assert s.currency == "INR" and s.excluded_currencies == {"USD": 1}

def test_disclose_share():
    ps = [_p(100, 200), _p(None, None)]
    assert summarize_compensation(ps).disclose_share == 0.5

def test_no_salary_yields_none_summary():
    s = summarize_compensation([_p(None, None)])
    assert s.median is None and s.sample_size == 0
```

- [ ] **Step 2: Run, expect fail.**

- [ ] **Step 3: Implement** using `statistics.median` and `statistics.quantiles(..., n=4)` guarded for `len < 4` (fall back to min/max). Skip non-positive salaries. Document the heuristic constants in comments.

- [ ] **Step 4: Run, expect pass.**

- [ ] **Step 5: Commit** `git commit -m "feat: salary normalization and currency-aware compensation summary"`.

---

### Task 5: Dedupe + skill normalization

**Files:**
- Modify: `src/talent_scout/normalize.py`
- Test: `tests/test_dedupe.py`, `tests/test_skills.py`

**Interfaces:**
- Produces:
  - `dedupe_postings(postings: list[JobPosting]) -> list[JobPosting]` collapsing ONLY exact duplicates: same `id`, or same non-empty `url`. Distinct openings at the same company/title/location are kept (do NOT collapse by triplet).
  - `canonicalize_skills(raw_counts: dict[str,int]) -> list[SkillCount]` merging variants via `SKILL_ALIASES` (`postgres`/`postgresql`→`PostgreSQL`, `js`/`javascript`→`JavaScript`, `node.js`/`nodejs`→`Node.js`), sorted desc, counted once per posting upstream.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_dedupe.py
from talent_scout.schemas import JobPosting
from talent_scout.normalize import dedupe_postings
def _p(i, url="u", title="Data Analyst", company="Acme", loc="BLR"):
    return JobPosting(id=i, title=title, company=company, location=loc, description="d",
        salary_min=None, salary_max=None, salary_currency="INR", salary_period="unknown", created=None, url=url)
def test_dedupe_exact_only():
    ps = [_p("1", url="a"), _p("1", url="a"), _p("2", url="b", title="data analyst")]
    assert len(dedupe_postings(ps)) == 2   # distinct openings kept

def test_dedupe_same_url():
    ps = [_p("1", url="x"), _p("2", url="x")]
    assert len(dedupe_postings(ps)) == 1
```

```python
# tests/test_skills.py
from talent_scout.normalize import canonicalize_skills
def test_variants_merged():
    out = canonicalize_skills({"Postgres": 3, "PostgreSQL": 2, "SQL": 5})
    d = {s.skill: s.count for s in out}
    assert d["PostgreSQL"] == 5 and d["SQL"] == 5
```

- [ ] **Step 2: Run, expect fail.**

- [ ] **Step 3: Implement** dedupe + canonicalize with the alias map as a module constant.

- [ ] **Step 4: Run, expect pass.**

- [ ] **Step 5: Commit** `git commit -m "feat: exact-dedupe and skill canonicalization"`.

---

### Task 6: Adzuna jobs tool

**Files:**
- Create: `src/talent_scout/tools/adzuna.py`, `src/talent_scout/tools/__init__.py`
- Test: `tests/test_adzuna.py`

**Interfaces:**
- Produces:
  - `map_adzuna_result(raw: dict, country: str) -> JobPosting`: Adzuna salaries are annualized in local currency, so default `salary_period="year"`; only downgrade to hour/month if the payload carries an explicit period field (do not guess from magnitude). Currency from `COUNTRY_CURRENCY[country]`. `id` from `raw["id"]`, `url` from `raw["redirect_url"]`, `description` from `raw["description"]` (strip HTML).
  - `make_jobs_tool(app_id, app_key, country) -> BaseTool` returning a `@tool` `search_jobs(what: str, where: str, max_days_old: int = 30, results_per_page: int = 50, page: int = 1) -> list[dict]` that GETs `https://api.adzuna.com/v1/api/jobs/{country}/search/{page}`, retries on 429/5xx with exponential backoff (max 3), and on final failure returns `[]` while logging (never raises out of the graph).
  - The tool docstring tells the model when to use it (LangChain tool-calling contract).

- [ ] **Step 1: Write failing tests** with `mocker.patch("requests.get")`:
  - `map_adzuna_result` maps fields, keeps annual period, maps currency.
  - `search_jobs` returns parsed list on 200.
  - `search_jobs` returns `[]` after exhausting retries on 429 (Review Focus #3) and does not raise.
- [ ] **Step 2: Run, expect fail.**
- [ ] **Step 3: Implement** the client and tool with a manual retry loop (`time.sleep(2**attempt)`, capped). Log via `logging.getLogger(__name__)`. Add a `shortcut:` comment on the salary-period handling naming its limit.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** `git commit -m "feat: adzuna jobs tool with retry/backoff"`.

---

### Task 7: LLM layer + settings

**Files:**
- Create: `src/talent_scout/llm.py`, `src/talent_scout/config.py`
- Test: `tests/test_llm.py`

**Interfaces:**
- Produces:
  - `config.Settings` loaded from `os.environ` after `dotenv.load_dotenv()` (no extra dependency), with `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, `ADZUNA_COUNTRY`, `REQUIRE_PLAN_APPROVAL`. Constants: `HIGH_MIN=20`, `MEDIUM_MIN=8`, `BATCH_SIZE=40`, `MAX_RETRIES=2`, `TARGET_POSTINGS=120`, `MIN_POSTINGS=10`.
  - `get_llm() -> BaseChatModel` via `init_chat_model(settings.LLM_MODEL, model_provider=settings.LLM_PROVIDER)`.
  - `structured(llm, Schema) -> Runnable` = `llm.with_structured_output(Schema)`.

- [ ] **Step 1: Write failing test** asserting `get_llm` raises `RuntimeError("Set LLM_PROVIDER/LLM_MODEL/LLM_API_KEY in .env")` when env vars are empty (monkeypatch), and returns an object exposing `with_structured_output` for a fake provider.
- [ ] **Step 2: Run, expect fail.**
- [ ] **Step 3: Implement** `config.py` and `llm.py`.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** `git commit -m "feat: provider-agnostic llm factory and settings"`.

---

### Task 8: Confidence + outlook scoring

**Files:**
- Create: `src/talent_scout/score.py`
- Test: `tests/test_confidence.py`, `tests/test_outlook.py`

**Interfaces:**
- Produces:
  - `confidence_for(supporting: int) -> Confidence` (>=HIGH_MIN→HIGH, >=MEDIUM_MIN→MEDIUM, else LOW).
  - `derive_outlook(analysis: Analysis) -> tuple[Outlook, str]`:
    - HARD_TO_FILL if `posting_count < 15` OR (`disclose_share < 0.3` AND median pay missing);
    - FAVOURABLE if `posting_count >= 60` and `disclose_share >= 0.5`;
    - else COMPETITIVE.
    Return a one-line reason citing the numbers used.

- [ ] **Step 1: Write failing tests** for boundaries (7→LOW, 8→MEDIUM, 20→HIGH) and each outlook branch with constructed `Analysis` objects.
- [ ] **Step 2: Run, expect fail.**
- [ ] **Step 3: Implement `score.py`** with thresholds from `config`.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** `git commit -m "feat: confidence and hiring-outlook heuristics"`.

---

### Task 9: Geo inference + graph skeleton (intake → plan → fetch → sufficiency/broaden → END)

**Files:**
- Create: `src/talent_scout/geo.py`, `src/talent_scout/graph.py`, `src/talent_scout/nodes/{intake,plan,fetch,broaden,sufficiency}.py`, `src/talent_scout/nodes/__init__.py`
- Test: `tests/test_geo.py`, `tests/test_graph_flow.py`, `tests/test_sufficiency.py`

**Interfaces:**
- Produces:
  - `geo.ADZUNA_COUNTRIES = {"gb","us","at","au","be","br","ca","ch","de","es","fr","in","it","jp","mx","nl","nz","no","pl","se","sg","za","dk"}`.
  - `geo.infer_country(location: str) -> str | None`: match city/state/country names (`"bangalore"/"bengaluru"→in`, `"london"→gb`, `"texas"/"austin"→us`, ...). Return `None` when unknown.
  - `build_graph(llm, jobs_tool, checkpointer=None) -> CompiledStateGraph`.
  - `intake_node`: normalize request; `country = infer_country(location)`; if `None`, leave it empty so clarify asks (Review Focus #4).
  - `plan_node`: build `SearchPlan` (title variants, `max_days_old=30`, `target_count=TARGET_POSTINGS`).
  - `fetch_node`: bind `jobs_tool` to `llm`, loop while the model requests tool calls (max 5 turns), execute, convert to `JobPosting`, `dedupe_postings`, set `postings`/`raw_counts`.
  - `sufficiency(state) -> Literal["broaden","analyze"]`: `analyze` if `len(postings) >= MIN_POSTINGS` or `retries >= MAX_RETRIES`, else `broaden`.
  - `broaden_node(state) -> dict`: MUST change the plan before retrying — add synonym titles, bump `page` target / `max_days_old` to 60, increment `retries`. Returns the updated `search_plan`.
- Edges: `START→intake→plan→fetch→(conditional)→{broaden→fetch | END}`. (Clarify/brief added later.)

- [ ] **Step 1: Write failing tests:**
  - `infer_country("Austin, Texas") == "us"`, `infer_country("London") == "gb"`, `infer_country("Atlantis") is None`.
  - Graph flow with a fake tool returning 12 postings → `retries == 0`, non-empty postings.
  - Thin case: fake tool returns 3 → `retries == 2`, graph reaches END.
  - Broaden changes the query (Review Focus #8): fake tool records calls; assert the second call's `max_days_old` is 60 (or titles list grew), not identical to the first.
- [ ] **Step 2: Run, expect fail.**
- [ ] **Step 3: Implement** geo, nodes, `build_graph`. Use `add_conditional_edges("fetch", sufficiency, {"broaden": "broaden", "analyze": END})` and `broaden → fetch` for now.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** `git commit -m "feat: geo inference and graph skeleton with broaden"`.

---

### Task 10: Clarifying pause (interrupt + resume)

**Files:**
- Create: `src/talent_scout/nodes/clarify.py`
- Modify: `src/talent_scout/graph.py`
- Test: `tests/test_pause_resume.py`

**Interfaces:**
- Produces:
  - `needs_clarification(state) -> Literal["clarify","skip"]`: clarify if:
    - the country could not be inferred, OR
    - the location is a bare state/country with no city, OR
    - the role is generic: tokenize the role lowercase; it is generic only when EVERY token is in `GENERIC_ROLES ∪ {"senior","junior","lead","sr","jr","staff","principal"}` (so `"Engineer"` is generic, `"Data Analyst"` is NOT because `"data"` is not generic).
  - `clarify_node(state) -> dict`: build 1–3 `ClarifyingQuestion` via structured LLM, then `answers = interrupt(payload)`; merge into `request`; vague answers (in `{"","idk","unknown","any","n/a"}`) get ONE re-ask, then a default with an assumption recorded (Review Focus #5).
- Edges: `START→intake→(clarify|skip)→{clarify→plan | plan→...}`.
- Review Focus #6: `interrupt()` re-runs the node on resume. Keep everything BEFORE `interrupt()` deterministic and side-effect free; do all state mutation AFTER the resumed value is returned.

- [ ] **Step 1: Write failing test**

```python
# tests/test_pause_resume.py
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from talent_scout.graph import build_graph
def test_ambiguous_request_pauses_then_resumes(fake_llm, fake_tool):
    g = build_graph(fake_llm, fake_tool, checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "abc"}}
    first = g.invoke({"request": {"role": "Engineer", "location": "Texas"}}, config=cfg)
    assert "__interrupt__" in first
    resumed = g.invoke(Command(resume={"role": "Software Engineer", "location": "Austin, Texas"}), config=cfg)
    assert resumed["request"]["location"] == "Austin, Texas"

def test_clear_request_skips_pause(fake_llm, fake_tool):
    g = build_graph(fake_llm, fake_tool, checkpointer=MemorySaver())
    out = g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, config={"configurable": {"thread_id": "x"}})
    assert "__interrupt__" not in out
```

- [ ] **Step 2: Run, expect fail.**
- [ ] **Step 3: Implement `clarify.py`** using `from langgraph.types import interrupt, Command`. Payload must be JSON-serializable. Wire the conditional edge.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** `git commit -m "feat: human-in-the-loop clarifying pause with resume"`.

---

### Task 11: Batch analysis (Send fan-out) + merge

**Files:**
- Create: `src/talent_scout/nodes/analyze.py`
- Modify: `src/talent_scout/graph.py`
- Test: `tests/test_batch_merge.py`

**Interfaces:**
- Produces:
  - `fan_out(state) -> list[Send]`: chunk by `BATCH_SIZE`; return `[Send("analyze_batch", {"batch_index": i, "batch": chunk}) ...]`.
  - `analyze_batch_node(state) -> dict`: `structured(llm, Analysis)` over the batch; return `{"batch_analyses": {str(batch_index): analysis}}` (keyed dict, so re-entry overwrites).
  - `merge_node(state) -> dict`: combine `batch_analyses.values()` → one `Analysis` (sum posting counts, recompute compensation over all postings via `summarize_compensation`, merge skills then `canonicalize_skills`), set `analysis`.
- Edges: `sufficiency == analyze` → `add_conditional_edges("analyze", fan_out, ["analyze_batch"])`; `analyze_batch → merge`; `merge → brief`.

- [ ] **Step 1: Write failing test** with a fake structured LLM returning a fixed `Analysis` per batch; 90 postings → `fan_out` returns 3 `Send` (BATCH_SIZE 40); `merge_node` → `demand.posting_count == 90` and merged skills. Add a re-entry case: run `merge_node` twice with the same keyed batches → counts do NOT double (Review Focus #9).
- [ ] **Step 2: Run, expect fail.**
- [ ] **Step 3: Implement** the three functions; wire `Send` edges.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** `git commit -m "feat: parallel batch analysis with Send and merge"`.

---

### Task 12: Brief generation with structured output + fallback

**Files:**
- Create: `src/talent_scout/nodes/brief.py`
- Modify: `src/talent_scout/graph.py`
- Test: `tests/test_brief_fallback.py`

**Interfaces:**
- Produces: `brief_node(state) -> dict`:
  1. Build a compact prompt from `analysis`, `search_plan`, `request`, `assumptions`, `len(postings)`.
  2. Call `structured(llm, MarketBrief)` for the narrative (`summary`, `insights` text, `recommended_title`).
  3. OVERRIDE every number with computed values (never trust the model): `outlook`/`outlook_reason` from `derive_outlook`; each insight's `confidence` from `confidence_for` and `supporting_postings` from the analysis size it came from; `salary_band_low = p25`, `salary_band_high = p75`; `top_skills = [s.skill for s in analysis.skills[:5]]`.
  4. On exception/validation error: retry once with a repair prompt containing the error string; on second failure build a deterministic fallback `MarketBrief` from `analysis` (Low confidence, outlook from rules) and append assumption "LLM brief failed; used rule-based fallback." (Review Focus #10 + #11).
  5. Fill `run_notes` (questions, answers, postings analysed, assumptions).

- [ ] **Step 1: Write failing tests:**
  - Normal: fake structured LLM returns a `MarketBrief` with wrong numbers → assert `outlook`, `salary_band_low/high`, `top_skills` and `supporting_postings` are the computed values, not the model's.
  - Malformed: fake LLM raises `ValidationError` twice → fallback brief (non-None, insights non-empty, assumption recorded).
  - Zero postings → valid brief, `outlook == HARD_TO_FILL`, no exception.
- [ ] **Step 2: Run, expect fail.**
- [ ] **Step 3: Implement** brief node + fallback builder; wire `merge → brief → END`.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** `git commit -m "feat: structured brief with computed overrides, retry and fallback"`.

---

### Task 13: Optional second pause (approve/edit search plan)

**Files:**
- Modify: `src/talent_scout/nodes/plan.py`, `src/talent_scout/graph.py`
- Test: `tests/test_pause_resume.py` (append)

**Interfaces:**
- Produces: `plan_gate_node(state) -> dict` calling `decision = interrupt({"plan": state.search_plan, "action": "approve_or_edit"})`; if `decision["approved"]` is False, replace `search_plan` with `decision["plan"]`. Gated by `settings.REQUIRE_PLAN_APPROVAL`.
- Edges: `clarify/skip → plan → plan_gate → fetch`.

- [ ] **Step 1: Write failing test** resuming with `Command(resume={"approved": False, "plan": {...}})` and asserting the fake tool received the edited plan's `what`/`where`.
- [ ] **Step 2: Run, expect fail.**
- [ ] **Step 3: Implement + wire.**
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** `git commit -m "feat: optional plan-approval pause"`.

---

### Task 14: CLI runner

**Files:**
- Create: `src/talent_scout/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Produces: `run_once(role, location, llm, jobs_tool, answers: dict | None) -> MarketBrief` driving the graph, detecting `__interrupt__`, collecting answers (supplied or via Typer prompt), re-invoking with `Command(resume=...)` until no interrupt remains; writes `brief.json`/`brief.md`.
- `cli()` Typer command: options `--role`, `--location`, `--out`.

- [ ] **Step 1: Write failing test** that `run_once` with pre-supplied `answers` returns a `MarketBrief` using fakes and never calls `typer.prompt` (patch it to raise).
- [ ] **Step 2: Run, expect fail.**
- [ ] **Step 3: Implement `cli.py`.**
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** `git commit -m "feat: cli runner handling the pause loop"`.

---

### Task 15: Key-gated integration test

**Files:**
- Create: `tests/test_integration.py`

**Interfaces:**
- Consumes: real `Settings` + `make_jobs_tool` + `get_llm`.
- Produces: `@pytest.mark.integration` test skipped unless `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` and `LLM_API_KEY` are set; runs one real fetch for a small location, one batched analysis, one brief. Asserts types only (not exact numbers).

- [ ] **Step 1:** Write the test with `pytestmark = pytest.mark.skipif(not all(os.getenv(k) for k in [...]), reason="needs real keys")`.
- [ ] **Step 2:** Run `pytest -q` now → it skips (does not fail).
- [ ] **Step 3:** Document in README that `make test-all` runs it once keys exist.
- [ ] **Step 4: Commit** `git commit -m "test: key-gated integration test"`.

---

### Task 16: Live-input rehearsal

**Files:**
- Create: `docs/rehearsal-checklist.md`

**Interfaces:**
- Consumes: the CLI. If no keys yet, rehearsal uses fixtures; re-run with real keys before the demo.

- [ ] **Step 1:** Run the CLI on at least 8 diverse inputs and record results: a clear request, a vague role (`Engineer`), a bare state (`Texas`), a niche role, a tiny town, a foreign city (`London`, `Austin`), a remote-only request, and a role with almost no postings.
- [ ] **Step 2:** For each, record: did it pause correctly, did it resume, postings count, brief validity, and any crash. Put in `docs/rehearsal-checklist.md`.
- [ ] **Step 3:** Fix any crash or wrong-pause before moving on; re-run.
- [ ] **Step 4: Commit** `git commit -m "docs: live-input rehearsal checklist"`.

---

### Task 17: Two sample runs

**Files:**
- Create: `samples/clear_request/{brief.json,brief.md,questions.md}`, `samples/ambiguous_request/{brief.json,brief.md,questions.md}`

**Interfaces:**
- Consumes: the CLI. If no keys are configured, generate samples with the fake tool + `tests/fixtures/postings.json` and note "generated with offline fixtures" in `questions.md`.

- [ ] **Step 1:** `python -m talent_scout.cli --role "Data Analyst" --location "Bangalore" --out samples/clear_request`.
- [ ] **Step 2:** `python -m talent_scout.cli --role "Engineer" --location "Texas" --out samples/ambiguous_request`, answering the questions, saving them.
- [ ] **Step 3:** Verify valid JSON (`python -c "import json;json.load(open(...))"`) and Markdown briefs.
- [ ] **Step 4: Commit** `git add samples && git commit -m "docs: two sample runs (clear and ambiguous)"`.

---

### Task 18: Optional minimal web UI

**Files:**
- Create: `src/talent_scout/web.py`
- Test: manual.

**Interfaces:**
- Produces: a Streamlit form (role, location) → runs the graph with `MemorySaver`; on `__interrupt__` render question inputs + a Resume button calling `Command(resume=...)`; render the Markdown brief.

- [ ] **Step 1:** Implement the form + pause handling with `st.session_state` holding the graph, config, and pending interrupt.
- [ ] **Step 2:** Run `streamlit run src/talent_scout/web.py`; manually verify clear runs through and ambiguous pauses then resumes.
- [ ] **Step 3: Commit** `git commit -m "feat: minimal streamlit ui with pause support"`.

---

### Task 19: Optional deployment

**Files:**
- Create: `DEPLOY.md`

**Interfaces:**
- Produces: instructions to deploy the Streamlit UI (Streamlit Community Cloud or Hugging Face Spaces) with secrets set in the platform dashboard, plus the public link in the README.

- [ ] **Step 1:** Deploy `web.py` (requires Task 18).
- [ ] **Step 2:** Set `ADZUNA_*` and `LLM_*` as platform secrets (never in the repo).
- [ ] **Step 3:** Add the live link to README; verify it opens and a clear request runs.
- [ ] **Step 4: Commit** `git commit -m "docs: deployment instructions and live link"`.

---

### Task 20: Optional long-term memory (stretch)

**Files:**
- Modify: `src/talent_scout/graph.py`, `src/talent_scout/cli.py`
- Test: `tests/test_pause_resume.py` (append)

**Interfaces:**
- Produces: a LangGraph `Store` (InMemoryStore) keyed by `user_id` that remembers preferred `currency` and reuses it on the next run.

- [ ] **Step 1: Write failing test** running twice with the same `user_id` and asserting the second run's request picked up the stored currency.
- [ ] **Step 2: Run, expect fail.**
- [ ] **Step 3: Implement:** `build_graph(..., store=...)`, read at intake, write after brief.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** `git commit -m "feat: long-term memory for user preferences"`.

---

### Task 21: README, write-up, demo script, submission checklist

**Files:**
- Modify: `README.md`
- Create: `docs/writeup.md`, `docs/demo-script.md`

- [ ] **Step 1: README:** what it does; ASCII graph diagram; setup (`cp .env.example .env`, fill keys, `make install`); run (`make run`, CLI examples, optional UI); samples; testing (`make test`, `make test-all`); known limitations (honest: LLM cost, Adzuna country coverage, salary heuristics, no applicant-side data so outlook is a proxy).
- [ ] **Step 2: `docs/writeup.md` (≤1 page), drafted incrementally as decisions are made:** Architecture (graph + state, why); Human-in-the-loop (where it pauses, how resume works); Failure modes (what it gets wrong and why); What's next.
- [ ] **Step 3: `docs/demo-script.md`:** 2–3 min beat sheet (open graph.py → explain state → show pause/resume → show brief → show one edge case).
- [ ] **Step 4: Submission checklist in README:** public repo, no secrets, no PDF, samples present, write-up link, demo link.
- [ ] **Step 5: Run full suite + lint** `make test && make lint`; fix issues.
- [ ] **Step 6: Commit** `git commit -m "docs: readme, write-up, demo script, submission checklist"`.

---

## Self-Review

**Spec coverage:** Intake + country (T9), HITL clarify pause (T10), plan+gather+dedupe+broaden≤2 (T6,T9), batching>200 (T11), three analysis dimensions (T4,T11), structured brief JSON+MD with all five sections (T2,T12), confidence tags + outlook (T8), edge cases (T4,T6,T10,T11,T12 Review Focus; rehearsal T16), must-haves (T3 state, T10 interrupt+checkpointer, T9 conditional edges, T6 @tool, T2/T12 Pydantic output), good-to-haves (T13 second pause, T11 Send, T12 fallback, T18 UI, T19 deploy), stretch memory (T20), deliverables (T17 samples, T21 write-up + README + demo).

**Test-fake contract:** `tests/conftest.py` defines `FakeStructuredLLM` with `bind_tools(tools) -> self`, `with_structured_output(schema) -> self`, and `invoke(messages)` returning a queued canned response keyed by schema type. Do not rely on `FakeListChatModel` for structured output or tool binding (Review Focus #7 from the plan review).

**Type consistency:** `Analysis`/`MarketBrief`/`JobPosting` are defined once in T2 and reused T4–T12; `build_graph(llm, jobs_tool, checkpointer, store=None)` is fixed in T9 and used by T10–T14 and T20; `SearchPlan` is produced in T9, edited in T13; `merge_dict` is defined in T3 and used in T11.

**Open risk:** No API keys are configured yet, so T16 rehearsal and T17 samples use fixtures until keys arrive; only T15 needs live keys. Rehearse again with real keys before the interview.
