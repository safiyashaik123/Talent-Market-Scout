"""Skill extraction and demand counting: deterministic, lower-bound, once per posting."""
import copy

import pytest

from scout import skills
from scout.skill_catalogue import CASE_SENSITIVE_OR_GUARDED, CATALOGUE, parse_alias
from scout.skills import analyse_skills, find_skills, markdown_section, normalise_text, summary_line
from tests.fakes import make_posting

PAD = " We offer a friendly team and a good workplace for you."  # pushes a description past 50 characters


def post(i, text, title="Data Analyst", **kw):
    return make_posting(i, title=title, description=text + PAD, **kw)


def ids(text):
    return set(find_skills(normalise_text(text)))


# ----------------------------------------------------------------------------- matching
@pytest.mark.parametrize("text,expected", [
    ("SQL Server experience", {"sql_server"}),                 # longer alias wins, SQL not double counted
    ("SQL Server and sql", {"sql_server", "sql"}),
    ("Excel, Python3 and C++17", {"excel", "python", "cpp"}),  # trailing digits after a symbol or word
    ("You will excel in a fast team", set()),                  # the verb, not the tool
    ("Let's Go! R is great", set()),                           # bare Go / R are never skills
    ("golang and r programming", {"go", "r"}),
    ("React to changes quickly", set()),
    ("Proficient in React.", {"react"}),
    ("Spark plug and swift delivery and rust on pipes", set()),
    ("MySQL and PostgreSQL", {"mysql", "postgresql"}),         # SQL is not found inside other words
    ("JavaScript developer", {"javascript"}),                  # Java is not found inside JavaScript
    ("ASP.NET and .NET core", {"dotnet"}),
    ("Problem‑solving and detail-oriented", {"problem_solving", "attention_to_detail"}),
    ("Django developer", {"django"}),                          # Python is NOT implied
])
def test_risky_phrases(text, expected):
    assert ids(text) == expected


def test_case_is_ignored_for_ordinary_skills():
    assert ids("sql") == ids("SQL") == ids("Sql") == ids("sQl") == {"sql"}
    assert ids("PYTHON and Tableau and tableau") == {"python", "tableau"}


def test_data_is_not_a_skill_in_any_case():
    assert ids("data Data DATA analysis of big data") == set()


@pytest.mark.parametrize("text,expected", [
    ("SAS programmer", {"sas"}), ("sas programmer", set()),
    ("ML models", {"machine_learning"}), ("ml models", set()),
])
def test_documented_case_sensitive_exceptions(text, expected):  # Excel moved to its own tests below (follow-up)
    assert ids(text) == expected


def test_a_skill_counts_once_per_posting_but_all_spellings_are_kept():
    found = find_skills(normalise_text("SQL, sql, SQL and Sql"))
    assert list(found) == ["sql"] and found["sql"] == {"SQL", "sql", "Sql"}


def test_normalise_text_handles_html_entities_and_invisible_characters():
    assert normalise_text("<p>SQL&amp;​ Python</p>\n\n  x") == "SQL& Python x"
    assert normalise_text(None) == "" and normalise_text(5) == ""
    assert ids("<b>Python</b>&nbsp;and&nbsp;SQL") == {"python", "sql"}


# ----------------------------------------------------------------------------- counting
def sample():
    return [
        post(1, "Python and SQL and Tableau"), post(2, "python, sql"), post(3, "Excel and Power BI"),
        post(4, "Strong communication skills and python"), post(5, "Great problem solving, communication skills"),
    ]


def test_counts_percentages_and_ranking():
    a = analyse_skills(sample())
    assert a.status == "available" and a.relevant_postings == 5 and a.analysable_postings == 5
    top = [(s.name, s.count, s.pct) for s in a.technical]
    assert top == [("Python", 3, 60.0), ("SQL", 2, 40.0)]          # count desc; one-posting skills are dropped
    assert [(s.name, s.count) for s in a.soft] == [("Communication", 2)]
    assert a.technical[0].supporting_ids == ["id1", "id2", "id4"]
    assert a.technical[0].matched_forms == {"Python": 1, "python": 2}
    assert a.technical_found == 5 and a.soft_found == 2             # Tableau, Excel, Power BI matched once each


def test_ties_are_broken_alphabetically():
    a = analyse_skills([post(1, "Tableau and Python"), post(2, "python and tableau")])
    assert [s.name for s in a.technical] == ["Python", "Tableau"]


def test_minimum_support_and_top_n():
    names = ["python", "sql", "java", "tableau", "docker", "linux", "git", "aws", "azure", "spark_x"]
    rows = []
    for i in range(2):  # 16 technical skills each in 2 postings
        rows.append(post(i, "python sql java tableau docker linux git aws azure kubernetes terraform ansible "
                            "jenkins mongodb redis hadoop"))
    a = analyse_skills(rows)
    assert len(a.technical) == skills.TOP_TECHNICAL == 15 and a.technical_found == 16
    assert len(analyse_skills([post(1, "python"), post(2, "sql")]).technical) == 0
    assert analyse_skills([post(1, "python"), post(2, "sql")]).status == "no_matches"
    _ = names


def test_top_five_soft_skills():
    text = ("communication skills teamwork leadership skills problem solving critical thinking "
            "time management attention to detail")
    a = analyse_skills([post(1, text), post(2, text)])
    assert len(a.soft) == skills.TOP_SOFT == 5 and a.soft_found == 7


def test_only_the_postings_passed_in_are_analysed():
    relevant = [post(1, "python"), post(2, "python")]
    other_search = [post(3, "java java"), post(4, "java")]
    assert [s.name for s in analyse_skills(relevant).technical] == ["Python"]
    assert {s.name for s in analyse_skills(relevant + other_search).technical} == {"Python", "Java"}


# ----------------------------------------------------------------------------- denominators
def test_description_threshold_is_fifty_characters():
    forty_nine = ("python " * 7)[:-1] + "x"  # 48 characters + "x"
    assert len(normalise_text(forty_nine)) == 49
    fifty = forty_nine + "x"
    assert len(normalise_text(fifty)) == 50
    rows = [make_posting(1, description=forty_nine), make_posting(2, description=fifty)]
    a = analyse_skills(rows)
    assert (a.analysable_postings, a.no_text_postings) == (1, 1)


def test_denominator_excludes_postings_without_text():
    rows = [post(1, "python"), post(2, "python"), make_posting(3, description=""), make_posting(4, description="short")]
    a = analyse_skills(rows)
    assert a.relevant_postings == 4 and a.analysable_postings == 2
    assert a.technical[0].pct == 100.0  # 2 of 2 analysable, not 2 of 4
    assert any("under 50 characters" in n for n in a.notes)


def test_empty_and_no_text_statuses():
    assert analyse_skills([]).status == "no_postings"
    a = analyse_skills([make_posting(1, description="")])
    assert a.status == "no_text" and a.technical == [] and a.catalogue_coverage_pct is None


def test_html_only_description_does_not_count_as_text():
    assert analyse_skills([make_posting(1, description="<p></p>" * 20)]).status == "no_text"


# ----------------------------------------------------------------------------- batching
def test_batched_result_equals_single_pass():
    rows = [post(i, ["python sql", "excel tableau", "python communication skills", "docker aws"][i % 4]) for i in range(450)]
    one = analyse_skills(rows, batch_size=10_000)
    batched = analyse_skills(rows)  # default batch size 50 -> 9 batches
    assert batched.batch_size == 50 and one.batch_size == 10_000
    strip = lambda a: a.model_dump(exclude={"batch_size"})  # noqa: E731
    assert strip(batched) == strip(one)
    assert analyse_skills(rows, batch_size=7).model_dump(exclude={"batch_size"}) == strip(one)
    assert batched.technical[0].count == 225  # python: two of the four patterns


def test_batch_size_must_be_positive():
    with pytest.raises(ValueError):
        analyse_skills([], batch_size=0)


# ----------------------------------------------------------------------------- honesty and traceability
def test_results_are_labelled_lower_bound_and_snippet_based():
    a = analyse_skills(sample())
    assert a.lower_bound is True and "Lower-bound" in a.basis and "snippet" in a.basis
    text = "\n".join(markdown_section(a))
    assert "lower-bound" in text.lower() and "at least 3 of 5 postings (at least 60.0%)" in text
    assert "snippet" in text


def test_truncation_is_detected_from_identical_lengths():
    rows = [make_posting(i, description=("python " * 100)[:500]) for i in range(10)]
    a = analyse_skills(rows)
    assert a.evidence.truncation_suspected and a.evidence.most_common_length == 500
    assert "10 of 10 descriptions are exactly 500 characters long, which indicates truncation" in " ".join(a.notes)
    assert not analyse_skills([post(i, "python " * i) for i in range(1, 9)]).evidence.truncation_suspected


def test_small_samples_never_claim_truncation():
    assert not analyse_skills([make_posting(i, description=("python " * 100)[:500]) for i in range(3)]).evidence.truncation_suspected


def test_supporting_ids_can_be_re_verified_against_the_text():
    rows = sample()
    a = analyse_skills(rows)
    by_id = {r["id"]: r for r in rows}
    for s in a.technical + a.soft:
        for pid in s.supporting_ids:
            assert s.id in find_skills(normalise_text(by_id[pid]["title"] + " | " + by_id[pid]["description"]))


def test_postings_are_not_mutated():
    rows = sample()
    before = copy.deepcopy(rows)
    analyse_skills(rows)
    assert rows == before


def test_analysis_is_deterministic():
    assert analyse_skills(sample()).model_dump() == analyse_skills(sample()).model_dump()


def test_markdown_includes_inline_confidence_when_given():
    a = analyse_skills(sample())
    tags = {"skill:python": {"level": "Low", "n": 3, "reasons": []}, "skills": {"level": "Medium", "n": 5, "reasons": ["limit: snippets."]}}
    text = "\n".join(markdown_section(a, tags))
    assert "Python: at least 3 of 5 postings (at least 60.0%) - Confidence: Low (n=3)" in text
    assert "Confidence: **Medium**" in text
    assert "median" not in text  # the word is reserved for the salary section


def test_summary_line():
    assert summary_line(analyse_skills(sample())).startswith("Skill analysis (lower bounds, catalogue")


# ----------------------------------------------------------------------------- catalogue validity
def test_catalogue_size_and_unique_ids():
    assert 110 <= len(CATALOGUE) <= 140
    assert len({s.id for s in CATALOGUE}) == len(CATALOGUE)
    assert {s.kind for s in CATALOGUE} == {"technical", "soft"}


def test_no_alias_belongs_to_two_skills():
    seen = {}
    for s in CATALOGUE:
        for a in s.aliases:
            key = (a.text.lower(), a.case_sensitive)
            assert key not in seen, f"{a.text} is in both {seen[key]} and {s.id}"
            seen[key] = s.id


def test_every_alias_matches_its_own_skill():
    for s in CATALOGUE:
        for a in s.aliases:
            text = f"We need {a.text} here"
            assert s.id in find_skills(text), f"{s.id}: alias {a.text!r} did not match itself"


def test_ambiguous_words_are_never_matched_bare():
    bare = {"go", "r", "spark", "swift", "rust", "data", "team", "c", "it", "excel", "react", "sap", "sas"}
    for s in CATALOGUE:
        for a in s.aliases:
            if a.text.lower() in bare:
                assert a.case_sensitive or a.not_before, f"{a.text} must be case-sensitive or guarded"


def test_soft_skills_are_phrase_or_unambiguous_single_words():
    for s in CATALOGUE:
        if s.kind == "soft":
            for a in s.aliases:
                assert " " in a.text or "-" in a.text or a.text in {"teamwork", "adaptability", "mentoring",
                                                                     "mentorship", "negotiation"}


def test_disclosed_exception_list_matches_the_catalogue():
    flagged = set()
    for s in CATALOGUE:
        for a in s.aliases:
            if a.case_sensitive or a.not_before:
                flagged.add(a.text)
    assert flagged == set(CASE_SENSITIVE_OR_GUARDED)


def test_parse_alias():
    a = parse_alias("=Excel!in,at,as")
    assert (a.text, a.case_sensitive, a.not_before) == ("Excel", True, ("in", "at", "as"))
    assert parse_alias("sql").case_sensitive is False


# ----------------------------------------------------------------------------- Excel in any case (follow-up)
# Excel is matched case-insensitively. The verb ("excel at communication") is excluded by CONTEXT, not by case:
#   * the word AFTER it: in, at, as, under, within, through, by, when, while, across, among
#   * the word BEFORE it: to, will, would, can, could, should, may, might, must, you, we, they, who, 'll
@pytest.mark.parametrize("text", [
    "Proficient in Excel and SQL", "Proficient in excel and sql", "PROFICIENT IN EXCEL AND SQL",
    "Skills: eXcEl, Power BI", "advanced excel", "Strong Excel skills", "knowledge of excel/sql",
    "MS-EXCEL reporting", "Microsoft EXCEL", "reporting in excel with pivot tables", "Excel-based reporting",
    "Excel", "excel", "EXCEL",
])
def test_excel_matches_in_any_case_in_a_technical_context(text):
    assert "excel" in ids(text), text


@pytest.mark.parametrize("text", [
    "excel at communication", "Excel at communication", "EXCEL AT COMMUNICATION",
    "You will excel in a fast team", "you will excel in this role", "you'll excel", "You\u2019ll excel here",
    "ability to excel", "the ability to quickly excel", "opportunity to excel",
    "candidates who excel under pressure", "people who excel", "we want you to excel",
    "will also excel", "can really excel", "should excel", "they excel", "we excel",
    "excel as a team player", "excel when working alone", "excel while learning", "excel within a team",
    "excel through hard work", "excel by delivering", "excel across teams", "excel among peers",
    "Excel in a fast-paced environment",
])
def test_the_verb_excel_is_not_the_spreadsheet_skill(text):
    assert "excel" not in ids(text), text


def test_excel_neighbours_are_not_matched():
    assert ids("Excellent communication skills, excels at teamwork, excellence") == {"communication", "teamwork"}
    assert ids("Excelsior Inc and Excello") == set()


def test_excel_with_the_verb_nearby_still_finds_the_tool():
    # A tool mention is kept even when the verb appears in the same sentence.
    assert ids("You will excel at analysis using Excel and SQL") == {"excel", "sql"}
    assert ids("Candidates who excel under pressure and know excel") == {"excel"}


def test_excel_keeps_longest_match_overlap_handling():
    found = find_skills(normalise_text("Excel VBA macros"))
    assert set(found) == {"vba"} and found["vba"] == {"Excel VBA"}   # "excel vba" masks the bare Excel
    assert find_skills(normalise_text("Microsoft Excel"))["excel"] == {"Microsoft Excel"}


def test_excel_is_counted_once_per_posting_and_in_demand_counts():
    a = analyse_skills([post(1, "Excel, excel and EXCEL"), post(2, "advanced excel"), post(3, "you will excel at sales")])
    top = {s.name: s for s in a.technical}
    assert top["Excel"].count == 2 and top["Excel"].supporting_ids == ["id1", "id2"]
    assert top["Excel"].matched_forms == {"EXCEL": 1, "Excel": 1, "excel": 2}  # spellings stay traceable
    assert a.catalogue_version == "2026.12-v2"


def test_trade_off_known_false_negatives_are_accepted_and_documented():
    # A real tool mention directly before one of the guarded words is skipped. Counts are lower bounds anyway.
    assert "excel" not in ids("We use Excel as our main reporting tool")
    assert "excel" not in ids("Excel in finance teams is common")
    assert "excel" not in ids("Strong skills in Excel when building models")


def test_trade_off_known_false_positive_is_documented():
    # The verb is excluded only when a listed word is next to it. Unlisted phrasing still matches; this is
    # the price of case-insensitive matching and is why the report says every count is a lower bound or estimate.
    assert "excel" in ids("Candidates excel with minimal supervision")


def test_no_other_ambiguity_safeguard_was_relaxed():
    case_sensitive = {a.text for s in CATALOGUE for a in s.aliases if a.case_sensitive}
    assert case_sensitive == {"SAS", "SAP", "CAD", "PLC", "PMP", "VBA", "REST", "ML", "SPSS", "DAX", "Snowflake",
                              "Flask", "iOS", "IaC", "React"}
    guarded = {a.text: (a.not_before, a.not_after) for s in CATALOGUE for a in s.aliases if a.not_before or a.not_after}
    assert set(guarded) == {"Excel", "React"}
    assert guarded["React"] == (("to", "quickly"), ())
    for text, expected in [("sas", set()), ("ml", set()), ("sap", set()), ("react to changes", set()), ("Go and R", set()),
                           ("Snowflake", {"snowflake"}), ("snowflake", set()), ("Rust and Swift and Spark", set())]:
        assert ids(text) == expected, text


def test_excel_alias_is_case_insensitive_with_both_guards():
    alias = next(a for s in CATALOGUE if s.id == "excel" for a in s.aliases if a.text == "Excel")
    assert alias.case_sensitive is False
    assert {"in", "at", "as"} <= set(alias.not_before) and {"to", "will", "you", "who"} <= set(alias.not_after)


def test_parse_alias_after_guard_syntax():
    a = parse_alias("Excel!in,at~To,will")
    assert (a.text, a.case_sensitive, a.not_before, a.not_after) == ("Excel", False, ("in", "at"), ("to", "will"))
    b = parse_alias("=React~can")
    assert (b.text, b.case_sensitive, b.not_before, b.not_after) == ("React", True, (), ("can",))
