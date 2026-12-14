# Talent Market Scout Agent

A human-in-the-loop AI agent that turns a hiring request into an evidence-backed
talent market brief: how many jobs are open, what they pay, which skills employers
want, and how hard the role will be to hire. Built with **LangGraph** and **LangChain**.

**Live app:** https://talent-market-scout-eugwqwkcpsyckyuup8yaa6.streamlit.app/

## Architecture

The whole agent is one LangGraph `StateGraph` over a typed state (`GraphState`).

```
START
  │
 intake ──► needs clarification? ── no ──► plan ──► (plan approval?) ──► fetch
  │                     │ yes                                            │
  │                  clarify ◄── interrupt() / Command(resume=…)         │
  │                     │                                                ▼
  │                     └──────────────► plan                     sufficient?
  │                                                                  │      │ no (≤2)
  │                                                                  │      ▼
  │                                                                  │   broaden ─► fetch
  │                                                                  │ yes
  │                                                                  ▼
  │                                                     analyze_start ──Send──► analyze_batch (×N)
  │                                                                              │
  │                                                                              ▼
  │                                                                            merge
  │                                                                              │
  │                                                                              ▼
  └────────────────────────────────────────────────────────────────────────  brief ─► END
```

- **State** (`state.py`): the request, search plan, postings, retry count, analysis,
  batch results (a keyed dict merged by `merge_dict`), the brief and assumptions.
- **Human-in-the-loop**: `clarify` pauses with `interrupt()`; a `MemorySaver`
  checkpointer lets `Command(resume=…)` continue on the same thread.
- **Routing**: two conditional edges (`clarify|skip`, `broaden|analyze`).
- **Tool calling**: Adzuna is exposed as a LangChain `@tool` bound to the model;
  if the model skips the tool, the node falls back to the plan. The graph handles
  broadening, so fetch does not make an extra model call after using the tool.
- **Analysis**: batches of up to 100 postings reduce model round-trips; requests over
  200 postings are split as required to stay within the context window.
- **Structured output**: the brief is a Pydantic `MarketBrief`. The model writes the
  narrative; the headline numbers (outlook, salary band, support counts) are
  **overwritten from computed analysis**, skill counts are capped at the number of
  postings, and the summary is replaced if it states a figure, so the brief cannot
  contradict its own data.

## Setup

```bash
cp .env.example .env      # then fill in your keys
pip install -e ".[dev]"   # or: make install
# install the package for your LLM provider, e.g. for Nvidia:
pip install langchain-nvidia-ai-endpoints
```

`.env` is git-ignored. Never commit it. The LLM provider is chosen by
`LLM_PROVIDER` (anything `langchain.chat_models.init_chat_model` supports), and
`LLM_API_KEY` is passed to it directly, so the same code works with Nvidia,
OpenAI, Anthropic, or Gemini.

## Run

```bash
python -m talent_scout.cli --role "Data Analyst" --location "Bangalore" --out out/run1
```

The CLI handles the pause: it prints the clarifying questions, reads your answers,
and resumes the same run.

Optional web UI (also handles the pause):

```bash
streamlit run streamlit_app.py
```

Long-term memory: pass a LangGraph `Store` to `build_graph(..., store=store,
user_id="you")` and it remembers the last currency across runs.

## Deploying the web UI

On Streamlit Community Cloud, add the same variables from `.env.example` under
**App settings → Secrets** (TOML), e.g. `LLM_PROVIDER = "nvidia"`. The app reads
them from `st.secrets` at startup, so no `.env` is needed (and none is deployed).

## Samples

`samples/clear_request/` (a clear request that runs straight through) and
`samples/ambiguous_request/` (one that triggers the clarifying pause), each with
`brief.json`, `brief.md` and `questions.md`. They are real runs against Adzuna and
the configured LLM; the ambiguous run records a failed analysis batch in its
assumptions, which shows the fallback working. Regenerate with
`python scripts/make_samples.py` (offline) or a real run through the CLI.

## Testing

```bash
make test        # unit + graph tests, no keys needed
make test-all    # also runs the key-gated integration test
```

## Known limitations

- Salary heuristics: Adzuna usually returns annualized pay; hourly/monthly figures
  are normalized (40h×52w) but the period is inferred, not guaranteed.
- Adzuna covers only some countries; an unknown location triggers a clarifying
  question instead of a silent wrong-country search.
- Mixed-currency postings: only the dominant currency is summarized; the rest are
  disclosed, not converted.
- Hiring outlook is a proxy from posting volume and pay disclosure — there is no
  applicant-side data.
- LLM calls cost money and the brief quality depends on the chosen model.

## Submission checklist

- [ ] Public GitHub repo
- [ ] No secrets and no assessment PDF committed
- [ ] `samples/` present
- [ ] Write-up (`docs/writeup.md`)
- [ ] Demo walkthrough (`docs/demo-script.md` + recording)
