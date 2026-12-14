# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request ("Data Analyst, Bangalore")
into an evidence-backed talent market brief built from real Adzuna job postings.

**Status: Day 5 (brief).** Working: typed state, clarification pause/resume, search planning, Adzuna tool
calling, dedupe, broaden-and-retry loop, relevance filtering, deterministic salary, skills, demand and
confidence analysis, and a recruiter-ready **Market Brief** (JSON + Markdown) written by a dedicated
`write_brief` node. Analysis is plain Python rather than an LLM call, so every number can be traced to the
postings; the LLM is used only for clarity, search planning, tool calling and borderline titles.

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
python -m scout.cli "Engineer" "Texas" --answer "Software engineer" --answer "Austin"   # pre-supply answers
python -m scout.cli "Data Analyst" "Bangalore" --out output/da-blr          # also write brief.json + brief.md
python -m scout.cli "Data Analyst" "Bangalore" --out samples/clear --aggregate-only   # public-safe sample
python -m scout.cli --diagram                    # print the graph as a Mermaid diagram
pytest -q                                        # tests (no API keys needed)
```

## Graph

```
START -> intake -> check_clarity --clear--> plan -> fetch -> filter_relevance --enough--> analyse_salary
                      |  ^                                       |  ^                          |
                unclear  | answers                         too few relevant  | (max 2 retries) v
                      v  |                                       v  |                    analyse_skills
                     clarify  (interrupt)                      broaden                         |
                                                                                               v
                                          preview <- assign_confidence <- analyse_demand <-----+
                                             |
                                        write_brief  (failed also goes to write_brief)
                                             |
                                            END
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

## Skills, demand and confidence (Day 4)

`analyse_skills`, `analyse_demand` and `assign_confidence` are plain Python: no LLM, no network, no
randomness. They read only the **relevant postings of the current run** (never the cache, never other
searches) and never modify a posting.

**Skills** are matched against a fixed, hand-written catalogue (`scout/skill_catalogue.py`, about 130
entries, technical and soft reported separately). Matching ignores case ("SQL", "sql" and "Sql" are one
skill), respects word boundaries ("Java" is not found in "JavaScript"), prefers the longest name ("SQL Server"
is not also counted as SQL) and counts a skill once per posting. Nothing is inferred ("Django" does not add
"Python"). A few ambiguous words get extra safeguards: `SAS`, `SAP`, `CAD`, `PLC`, `PMP`, `VBA`, `DAX`, `REST`, `ML`,
`SPSS`, `Snowflake`, `Flask`, `iOS`, `IaC` and `React` are case-sensitive (and `React` is skipped before
to/quickly); Go, R, Spark, Swift and Rust only match as phrases such as "golang" or "r programming".
`Excel` is matched in any case ("excel", "EXCEL") but not when it reads as the English verb: it is skipped
before in/at/as/under/within/through/by/when/while/across/among ("excel at communication") and after
to/will/would/can/could/should/may/might/must/you/we/they/who/'ll ("ability to excel", "you will excel"). Known
trade-offs: a real tool mention right before one of those words ("Excel as our main tool") is missed, and an
unlisted verb phrasing ("candidates excel with minimal supervision") would still match. Both are covered by tests. Top 15 technical and top 5 soft skills are shown, each with
at least 2 supporting postings.

- **Counts and percentages are lower bounds.** Adzuna's search API returns description snippets (about 500
  characters in the inspected data), so a skill mentioned only in the unseen part is not counted. The report
  says "at least N of M postings (at least X%)". M counts postings with at least 50 characters of
  description. If most descriptions share one length, the report says so ("indicates truncation").
- The catalogue is not mined from data, so the report also gives its coverage (the share of analysable
  postings that mention at least one catalogue skill).

**Demand** reports employers (names grouped after lowercasing, dropping punctuation, a leading "the" and
trailing legal suffixes such as Pvt/Ltd/Inc; the original spellings are always listed), posting recency
(windows of 7/14/30 days within the search range, weekly counts, newest/oldest, typical age) and contract
fields. Contract time and type are shown exactly as Adzuna states them, with a "not stated" bucket; **the
contract type and the working arrangement (remote/hybrid/on-site) are never inferred** from descriptions.
When Adzuna reports more matches than were fetched, volume figures are marked as lower bounds.

**Confidence tags** (Low/Medium/High) describe the evidence behind an insight; they are not probabilities.
The level is the lowest of a size level (30+ supporting postings High, 10-29 Medium, fewer Low; rule-of-thumb
thresholds) and every limit that applies: few relevant postings, more than 20% of postings kept without a
model title check, evidence covering under 50% (Medium) or 25% (Low) of the relevant postings, a truncated
fetch sample (volume and recency), skills always at most Medium (snippets), and salary always at most Medium
(unverified annual-amounts assumption). An unavailable insight gets no tag.

The salary analysis is unchanged by Day 4: `tests/test_salary_regression.py` compares it with golden files
generated from the pre-Day-4 code (`tests/golden/`).

## The Market Brief (Day 5)

`write_brief` runs last (also after `failed`) and is deterministic: no LLM, no network. It builds a Pydantic
`MarketBrief` (`scout/brief_schemas.py`) and renders it as JSON and readable Markdown:

1. **Summary** (2-3 sentences). 2. **Insights**, each with a confidence tag and the number of postings behind it.
3. **Recommendations**: suggested job title, salary band (middle 50%, median, share of postings disclosing pay)
and top skills. 4. **Hiring outlook**: exactly one of Favourable / Competitive / Hard to fill, with a one-line
reason. 5. **Run notes**: questions asked, answers given, postings analysed, assumptions.
It also carries data-quality warnings (including partial fetch failures, with credentials redacted),
limitations and Adzuna attribution. `generated_at` comes from an injected clock, so tests are reproducible.

**Hiring outlook rubric (a demand-side proxy, NOT a measurement of talent supply).** Three signals:
volume (100+ relevant postings; the sample is capped by the search target), freshness (50%+ of dated postings
in the last 14 days) and employer breadth (15+ distinct employers, top 3 holding at most 50%). All three high =
Hard to fill, one or two = Competitive, none = Favourable. These thresholds are judgement calls, not
validated. Confidence is the lowest of the volume/recency/employer tags, never above Medium, and Low when
fewer than 10 postings are relevant.

**Detail levels.** The default brief includes a per-posting evidence index and is for your own machine
(`--out` refuses `samples` folders without `--aggregate-only`). `--aggregate-only` uses a structural allow-list:
no posting ids, titles, links, locations, descriptions, raw notes or predicted-salary ranges, and employers are
shown as "Employer 1..N". Adzuna requires attribution ("The Adzuna API", linked to adzuna.co.uk), which every
brief carries. Aggregate-only output reduces the risk but **does not resolve every Adzuna licensing question**;
read Adzuna's terms yourself before publishing anything.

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
| `scout/skill_catalogue.py` | The curated skill vocabulary and its aliases |
| `scout/skills.py` | Deterministic skill matching, lower-bound counts, report section |
| `scout/demand.py` | Employers, recency, contract fields, report section |
| `scout/confidence.py` | Low/Medium/High tags from sample size and evidence quality |
| `scout/analysis_schemas.py` | Pydantic models for the Day 4 results |
| `scout/brief_schemas.py` | Pydantic models for the brief |
| `scout/brief.py` | Brief assembly, outlook rubric, aggregate projection, Markdown/JSON rendering |
| `scout/adzuna_client.py` | HTTP, retries with backoff, disk cache, normalisation |
| `scout/llm.py` | Gemini setup and retry wrapper for structured output |
| `scout/schemas.py` | Pydantic models |
| `scout/prompts.py` | All prompts |
| `scout/dedupe.py` | Duplicate removal |

## Known limitations

- Adzuna returns about 500-character snippets, so skill counts are lower bounds; salary data is sparse and unverified as annual.
- The hiring outlook uses demand signals only; talent supply is not measured and there is no trend over time.
- A posting with no `salary_is_predicted` flag is treated as not predicted (a known issue awaiting a separate fix).

- Tested with fake LLM/jobs objects; the live Gemini and Adzuna calls are only as verified as your own runs.
- Adzuna's supported-country list in `adzuna_client.py` is from memory; check developer.adzuna.com.
- Free-tier Gemini limits vary by model and account; set `GEMINI_MODEL` in `.env` to a model your quota allows.
