# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request ("Data Analyst, Bangalore")
into an evidence-backed talent market brief built from real Adzuna job postings.

**Status: Day 2 in progress.** Working: typed state, clarification pause/resume, search planning,
Adzuna tool calling, dedupe, broaden-and-retry loop, relevance filtering, deterministic salary
analysis, failure handling. Skills, demand analysis and the structured brief are still to come (the
`preview` node is a placeholder that reports real counts and the salary section).

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then open .env and add your keys
```

## Run

```powershell
python -m scout.cli "Data Analyst" "Bangalore"   # clear request: no pause
python -m scout.cli "Engineer" "Texas"           # ambiguous: pauses and asks questions
python -m scout.cli --diagram                    # print the graph as a Mermaid diagram
pytest -q                                        # tests (no API keys needed)
```

## Graph

```
START -> intake -> check_clarity --clear--> plan -> fetch -> filter_relevance --enough--> analyse_salary -> preview -> END
                      |  ^                                       |  ^
                unclear  | answers                         too few relevant  | (max 2 retries)
                      v  |                                       v  |
                     clarify  (interrupt)                      broaden
```

Any node can route to `failed`, which explains the problem instead of inventing insights.

## Salary analysis: how to read the numbers

`analyse_salary` is plain Python (no LLM). It uses only **non-predicted** postings with a complete,
positive, ordered range; the statistic is the median and 25th-75th percentile of each range's midpoint,
shown only with at least 5 such postings. Adzuna-**predicted** salaries are counted and their raw
observed range is shown in a separate, labelled block, never in the statistics. Postings are never
modified, and every posting is counted in exactly one bucket (including the excluded ones).

Assumptions (also printed in every report):
- **Units:** Adzuna's `salary_min`/`salary_max` are treated as annual amounts in local currency. Adzuna's
  documentation does not state this; it is supported by 5 inspected listings (India, US), not verified
  for every posting. No conversion is applied.
- **Country:** each posting's `source_country` is the country of the Adzuna request that returned it,
  never guessed from the job's location text. Different countries are never pooled.
- **Currency:** ISO 4217 code of the country (Unicode CLDR); an unlisted country gives `currency_unknown`
  and no figures. Adzuna does not publish this mapping; `pip install babel` lets the tests cross-check it.

## Layout

| File | Job |
|---|---|
| `scout/state.py` | Typed graph state (`ScoutState`) |
| `scout/graph.py` | Builds the `StateGraph`, nodes and conditional edges |
| `scout/nodes.py` | One function per step |
| `scout/routing.py` | The two routing decisions |
| `scout/tools.py` | Adzuna exposed as a LangChain `@tool` |
| `scout/relevance.py` | Rules plus batched LLM review of borderline titles |
| `scout/salary.py` | Deterministic salary statistics, currency table, report section |
| `scout/adzuna_client.py` | HTTP, retries with backoff, disk cache, normalisation |
| `scout/llm.py` | Gemini setup and retry wrapper for structured output |
| `scout/schemas.py` | Pydantic models |
| `scout/prompts.py` | All prompts |
| `scout/dedupe.py` | Duplicate removal |

## Known limitations (so far)

- Tested with fake LLM/jobs objects; the live Gemini and Adzuna calls are only as verified as your own runs.
- Adzuna's supported-country list in `adzuna_client.py` is from memory; check developer.adzuna.com.
- Free-tier Gemini limits vary by model and account; set `GEMINI_MODEL` in `.env` to a model your quota allows.
