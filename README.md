# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request ("Data Analyst, Bangalore")
into an evidence-backed talent market brief built from real Adzuna job postings.

**Status: Day 1 skeleton.** Working: typed state, clarification pause/resume, search planning,
Adzuna tool calling, dedupe, broaden-and-retry loop, failure handling. The analysis, salary
statistics, skills and the structured brief are added on Day 2 (the `preview` node is a placeholder
that reports real counts only).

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
START -> intake -> check_clarity --clear--> plan -> fetch --enough--> preview/analyse -> END
                      |  ^                              |  ^
                unclear  | answers                  too few  | (max 2 retries)
                      v  |                              v  |
                     clarify  (interrupt)             broaden
```

Any node can route to `failed`, which explains the problem instead of inventing insights.

## Layout

| File | Job |
|---|---|
| `scout/state.py` | Typed graph state (`ScoutState`) |
| `scout/graph.py` | Builds the `StateGraph`, nodes and conditional edges |
| `scout/nodes.py` | One function per step |
| `scout/routing.py` | The two routing decisions |
| `scout/tools.py` | Adzuna exposed as a LangChain `@tool` |
| `scout/adzuna_client.py` | HTTP, retries with backoff, disk cache, normalisation |
| `scout/llm.py` | Gemini setup and retry wrapper for structured output |
| `scout/schemas.py` | Pydantic models |
| `scout/prompts.py` | All prompts |
| `scout/dedupe.py` | Duplicate removal |

## Known limitations (so far)

- Tested with fake LLM/jobs objects; the live Gemini and Adzuna calls are only as verified as your own runs.
- Adzuna's supported-country list in `adzuna_client.py` is from memory; check developer.adzuna.com.
- Free-tier Gemini limits vary by model and account; set `GEMINI_MODEL` in `.env` to a model your quota allows.
