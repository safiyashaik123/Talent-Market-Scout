# Talent Market Scout - Architecture and Design

## Architecture

Talent Market Scout is a Python application built with LangGraph, Pydantic, and the Adzuna Jobs API. Its workflow is implemented as a typed `StateGraph`, with shared state carrying the search request, retrieved postings, clarification responses, analysis results, and final brief.

The LLM has four responsibilities: judging whether the request is clear, planning the search, calling the search tool, and reviewing borderline job titles after rule-based filtering. During the fetch step, the Adzuna `search_jobs` function, defined with `@tool`, is bound to the model. This allows the model to invoke the job-search tool through the workflow.

## Human-in-the-loop and routing

The clarity step can route the workflow to ask the user for clarification, proceed to planning, or fail when the request cannot be handled. Clarification is capped at two rounds. The workflow uses LangGraph's `interrupt()` to pause and `Command(resume=...)` to continue, with `MemorySaver` preserving workflow state.

After retrieval and relevance filtering, the workflow checks whether enough relevant postings were found. If not, it can broaden the search and retry, with at most two retries, or fail. Assumptions stated by the clarity step are recorded in the run notes. Every failure path inside the graph still produces an honest failed brief; setup and LLM-quota errors stop the CLI with a clear message.

## Analysis and output

Analysis is performed with deterministic Python logic rather than asking the LLM to calculate market statistics. The application calculates salary statistics, skills demand, employer counts, confidence, and hiring outlook. Salary summaries exclude postings marked as Adzuna-predicted; however, postings without a prediction flag are treated as not predicted. This is a known data-quality limitation and is disclosed in the brief.

The hiring-outlook and confidence thresholds are judgement calls selected for this project and justified in the README. The final brief is validated with Pydantic and written in both JSON and readable Markdown. Run notes capture clarification questions and answers, posting counts, and stated assumptions.

## Reliability, limitations, and trade-offs

The workflow handles partial fetch failures and reports incomplete samples instead of presenting them as complete market coverage. Salary bands are withheld when there is insufficient usable salary data. Adzuna descriptions may be truncated, so extracted skill counts are lower-bound signals rather than complete skill-demand measurements. Hiring outlook reflects demand-side posting signals, not the availability or quality of candidates.

Public sample outputs use aggregate-only data to reduce exposure of Adzuna listing information, but this does not settle the licensing question. Credentials are kept outside the source code. The test suite contains 408 tests.

The main design trade-off is that the assignment PDF describes passing postings to an LLM for analysis. I instead use deterministic Python calculations for market statistics. This improves reproducibility, auditability, and resistance to hallucinated numbers, while keeping the LLM focused on interpreting requests and handling workflow decisions.

## Next steps

Future improvements include obtaining fuller job descriptions, adding more data sources, validating salary metadata more robustly, calibrating outlook thresholds against historical outcomes, and adding continuous integration.
