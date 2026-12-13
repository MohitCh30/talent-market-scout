# Talent Market Scout Agent - Write-up

## Architecture

The agent is a single LangGraph `StateGraph` over a typed `GraphState`. Every step
is a node: `intake` normalizes the request, `clarify` pauses for missing detail,
`plan` turns it into a search plan, `fetch` gathers postings through a tool-calling
loop, `broaden` widens the query when too few come back, `analyze_batch` runs in
parallel via `Send`, `merge` combines the batches, and `brief` produces the final
Pydantic `MarketBrief`.

I kept the state typed and flat so each field is explainable: `request`,
`search_plan`, `postings`, `retries`, `analysis`, `batch_analyses`, `brief`,
`assumptions`. Batch results are a dict keyed by batch index with a `merge_dict`
reducer, so re-entering analysis overwrites rather than double-counts.

The LLM is provider-agnostic: `get_llm()` calls `init_chat_model` with the
provider from `LLM_PROVIDER` and passes `LLM_API_KEY` explicitly, so the same code
runs on Nvidia, OpenAI, Anthropic or Gemini. The Adzuna country is inferred from
the location (or asked) and always passed to the fetch tool, so the query and the
currency label cannot disagree.

## Human-in-the-loop

`clarify` is the pause. It is entered only when `needs_clarification` says the
country is unknown, the location is a bare region, or the role is generic
("Engineer" but not "Data Analyst"). The node calls `interrupt(payload)`; the CLI
collects answers and resumes with `Command(resume=answers)` on the same thread
(a `MemorySaver` checkpointer holds the paused state). Question generation is
rule-based on purpose: `interrupt()` re-runs the node on resume, so anything before
it must be deterministic. An optional second pause lets the user approve or edit the
search plan before fetching. The same pause loop is implemented in the CLI and a
minimal Streamlit UI.

When a LangGraph `Store` is passed, a memory node reads and writes the user's last
currency, so preferences persist across runs.

## Failure modes (honest)

- Salary period is inferred, not guaranteed; mixed units are normalized but a
  wrong period would skew the median.
- Only the dominant currency is summarized; others are disclosed, not converted.
- Country inference is a small place table, not a geocoder; unusual locations fall
  back to asking or to `ADZUNA_COUNTRY`.
- With very few postings the outlook is "Hard to fill" by rule, which may just mean
  thin data, not scarce talent.
- The LLM can still write vague narrative; the numbers are trustworthy because they
  are overwritten, but the prose is only as good as the model.
- The model's tool call is best-effort; if it does not call the search tool the node
  falls back to the plan, which is less adaptive.

## What's next

- Real ATS data and applicant funnel signals to make the outlook causal.
- An embedding-based skill taxonomy instead of an alias map.
- Currency conversion with a dated FX source.
- Caching and a small eval harness that scores briefs against a rubric.
