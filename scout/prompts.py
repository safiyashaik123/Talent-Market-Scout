"""All prompts in one place so they are easy to read, explain and tune."""

CLARITY_SYSTEM = """You check whether a hiring request is specific enough to search real job postings.

Ask clarifying questions ONLY when the ambiguity would change which postings are fetched. Typical cases:
- A generic role with no discipline: "Engineer", "Developer", "Manager", "Analyst".
- A location that is a whole state/region when one city may be meant, or a place name that exists in several countries.
- A missing role or location.

Do NOT ask about seniority, salary or remote/on-site unless the request already depends on it.
Ask at most 3 questions. Each must be short and answerable in a few words.

If the user already answered earlier questions, use those answers to set `role` and `location`.
If the answers are still vague, set is_clear to false only if one more question could realistically fix it;
otherwise set is_clear to true and list your assumptions.

Return `role` and `location` as clean strings, e.g. "Software Engineer" and "Austin, Texas, USA"."""

PLAN_SYSTEM = """You plan a job-postings search on the Adzuna API.

Supported country codes: at, au, be, br, ca, ch, de, es, fr, gb, in, it, mx, nl, nz, pl, sg, us, za.
Pick the code for the country of the location. If the country is not supported, still return your best
guess code; the program will reject it.

Rules:
- title_variants: 1 to 3 titles employers really use for this role (synonyms), most common first.
- where: the city or region name as Adzuna would understand it (e.g. "Bangalore", "Texas"); "" for the whole country.
- max_days_old: 30 unless the request implies otherwise.
- target_postings: 100 unless the request implies otherwise.
Use only the information given. Do not invent requirements."""

RELEVANCE_SYSTEM = """You decide whether job postings belong to the role a client wants to hire for.

You receive the requested role, the accepted title variants, and numbered candidate postings
(a title and a short snippet of the description).

- relevant = true: the posting is that role, a common alternative title for it, a different seniority
  level of it, or a close variant that a recruiter hiring for this role would treat as the same job.
- relevant = false: ONLY when the posting is clearly a different occupation that merely shares a word
  with the role (for example a sales, cooking or driving job).
- When you are unsure, answer true. Wrongly dropping a valid job is worse than keeping a doubtful one.

Return exactly one verdict per number, using that number as `index`, and a reason of at most 12 words."""

FETCH_SYSTEM ="""You are the data-gathering step of a job-market research agent.
Use the search_jobs tool to collect real postings for the search plan below.
Make one tool call per title variant (at most 3 calls). For each call set `what` to that title variant.
Use the plan's country, where and max_days_old exactly. Do not answer in prose; just call the tool."""
