"""Tests for relevance filtering: rules, batching, caching, fallbacks and traceability."""
import copy
import json

import pytest

from scout import llm as llm_module
from scout.relevance import RelevanceFilter, judge_posting
from scout.schemas import TitleVerdict, TitleVerdicts
from tests.fakes import candidates_in, make_posting, verdicts_for

VARIANTS = ["data analyst"]
ROLE = "Data Analyst"


class RelLLM:
    """Minimal chat-model stand-in that only understands the relevance schema."""

    def __init__(self, respond):
        self.respond = respond
        self.prompts: list[str] = []

    def with_structured_output(self, schema):
        assert schema is TitleVerdicts
        return self

    def invoke(self, messages):
        text = messages[-1].content
        self.prompts.append(text)
        return self.respond(text)


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    monkeypatch.setattr(llm_module, "_sleep", lambda s: None)
    monkeypatch.delenv("LLM_MIN_INTERVAL_SECONDS", raising=False)


def post(i, title, description="Work with SQL dashboards and reports."):
    return make_posting(i, title=title, description=description)


# ----------------------------------------------------------------------------- rules
def test_title_with_seniority_noise_and_plural_is_included():
    for title in ["Senior Data Analyst - Pricing", "Data Analysts (Remote)", "JUNIOR DATA ANALYST", "Lead Data Analyst II"]:
        j = judge_posting(post(1, title), VARIANTS)
        assert j.verdict == "include", title


def test_all_words_present_but_not_as_a_phrase_goes_to_model_review():
    # Rules cannot tell "Data & Business Analyst" (fine) from "Data Entry Analyst" (a different job).
    for title in ["Analyst, Data Operations", "Data & Business Analyst", "Data Entry Analyst"]:
        j = judge_posting(post(1, title), VARIANTS)
        assert j.verdict == "borderline" and "not as a phrase" in j.reason, title


def test_entry_level_wording_is_not_confused_with_data_entry():
    assert judge_posting(post(1, "Entry Level Data Analyst"), VARIANTS).verdict == "include"
    assert judge_posting(post(2, "Data Entry Operator"), VARIANTS).verdict == "borderline"
    # a requested variant may itself carry a level word; it is ignored when matching
    assert judge_posting(post(3, "Data Analyst"), ["entry level data analyst"]).verdict == "include"


def test_partial_title_overlap_is_borderline_not_excluded():
    for title in ["Data Engineer", "Financial Analyst", "Data Entry Operator"]:
        assert judge_posting(post(1, title), VARIANTS).verdict == "borderline", title


def test_description_evidence_makes_an_unrelated_title_borderline():
    p = post(1, "Reporting Specialist", "You will work as a data analyst supporting finance.")
    j = judge_posting(p, VARIANTS)
    assert j.verdict == "borderline" and "description mentions" in j.reason


def test_no_evidence_is_excluded_with_a_reason():
    j = judge_posting(post(1, "Pastry Chef", "Bake bread and cakes."), VARIANTS)
    assert j.verdict == "exclude" and "no title or description evidence" in j.reason
    assert "'data analyst'" in j.reason


def test_missing_description_is_handled_and_explained():
    for desc in ("", None):
        p = post(1, "Pastry Chef")
        p["description"] = desc
        j = judge_posting(p, VARIANTS)
        assert j.verdict == "exclude" and "no description available" in j.reason


def test_missing_title_does_not_crash():
    p = post(1, "")
    p["title"] = None
    assert judge_posting(p, VARIANTS).verdict == "exclude"


def test_the_requested_role_counts_even_if_the_plan_variants_miss_it():
    f = RelevanceFilter(RelLLM(verdicts_for(lambda t: True)))
    result = f.run([post(1, "Pricing Analyst")], variants=["data analyst"], role="Pricing Analyst")
    assert len(result.relevant) == 1 and result.stats["llm_calls"] == 0


# ----------------------------------------------------------------------------- traceability
def test_originals_are_untouched_and_every_posting_is_accounted_for():
    postings = [post(1, "Data Analyst"), post(2, "Pastry Chef", "Bake."), post(3, "Data Engineer")]
    before = copy.deepcopy(postings)
    result = RelevanceFilter(RelLLM(verdicts_for(lambda t: "engineer" not in t.lower()))).run(postings, VARIANTS, ROLE)
    assert postings == before  # nothing mutated
    assert len(result.relevant) + len(result.exclusions) == len(postings)
    assert [p["id"] for p in result.relevant] == ["id1"]
    reasons = {e["title"]: (e["source"], e["reason"]) for e in result.exclusions}
    assert reasons["Pastry Chef"][0] == "rule" and "no title or description evidence" in reasons["Pastry Chef"][1]
    assert reasons["Data Engineer"][0] == "llm" and reasons["Data Engineer"][1].startswith("model review:")
    assert result.relevant[0] is postings[0]  # same object: description and metadata preserved


# ----------------------------------------------------------------------------- LLM batching
def test_borderline_titles_are_deduplicated_and_sent_in_one_call():
    postings = [post(1, "Data Engineer"), post(2, "Data Engineer"), post(3, "Data Specialist"),
                post(4, "Financial Analyst"), post(5, "Data Analyst")]
    llm = RelLLM(verdicts_for(lambda t: True))
    result = RelevanceFilter(llm).run(postings, VARIANTS, ROLE)
    assert len(llm.prompts) == 1  # one call for everything
    assert [t for _, t in candidates_in(llm.prompts[0])] == ["Data Engineer", "Data Specialist", "Financial Analyst"]
    assert result.stats["llm_calls"] == 1 and len(result.relevant) == 5


def test_a_large_number_of_borderline_titles_is_split_into_batches():
    postings = [post(i, f"Data Specialist {i}") for i in range(130)]
    llm = RelLLM(verdicts_for(lambda t: True))
    result = RelevanceFilter(llm, batch_size=60).run(postings, VARIANTS, ROLE)
    assert len(llm.prompts) == 3  # 60 + 60 + 10
    assert [len(candidates_in(p)) for p in llm.prompts] == [60, 60, 10]
    assert len(result.relevant) == 130


def test_known_verdicts_prevent_repeat_calls_across_retry_rounds():
    postings = [post(1, "Data Engineer")]
    first = RelLLM(verdicts_for(lambda t: False))
    r1 = RelevanceFilter(first).run(postings, VARIANTS, ROLE)
    assert len(first.prompts) == 1 and r1.exclusions
    second = RelLLM(verdicts_for(lambda t: True))
    r2 = RelevanceFilter(second).run(postings + [post(2, "Data Analyst")], VARIANTS, ROLE, known_verdicts=r1.verdicts)
    assert second.prompts == []  # the earlier verdict was reused, not re-asked
    assert [p["id"] for p in r2.relevant] == ["id2"]


def test_disk_cache_is_reused_by_a_new_filter_instance(tmp_path):
    postings = [post(1, "Data Engineer")]
    RelevanceFilter(RelLLM(verdicts_for(lambda t: False)), cache_dir=tmp_path).run(postings, VARIANTS, ROLE)
    later = RelLLM(verdicts_for(lambda t: True))
    result = RelevanceFilter(later, cache_dir=tmp_path).run(postings, VARIANTS, ROLE)
    assert later.prompts == []
    assert result.stats["cache_hits"] == 1 and len(result.exclusions) == 1  # cached "not relevant" applied


def test_disk_cache_is_separate_per_role(tmp_path):
    postings = [post(1, "Data Engineer")]
    RelevanceFilter(RelLLM(verdicts_for(lambda t: False)), cache_dir=tmp_path).run(postings, VARIANTS, ROLE)
    other = RelLLM(verdicts_for(lambda t: True))
    RelevanceFilter(other, cache_dir=tmp_path).run(postings, ["data engineer pipeline"], "Data Engineer Pipeline")
    assert len(other.prompts) == 1  # different role => cache miss


# ----------------------------------------------------------------------------- failure handling
def test_quota_error_keeps_borderline_postings_and_does_not_cache_them(tmp_path):
    class Quota:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    postings = [post(1, "Data Engineer"), post(2, "Data Analyst"), post(3, "Pastry Chef", "Bake.")]
    result = RelevanceFilter(Quota(), cache_dir=tmp_path).run(postings, VARIANTS, ROLE)
    assert [p["id"] for p in result.relevant] == ["id1", "id2"]  # doubtful job KEPT, rule-excluded job still excluded
    assert result.verdicts["data engineer"]["source"] == "fallback"
    assert result.stats["kept_unverified"] == 1
    assert any("kept unverified" in n for n in result.notes)
    assert not list(tmp_path.rglob("*.json"))  # fallbacks must be retried next run, not cached


def test_after_one_quota_failure_later_batches_do_not_hammer_the_api():
    class Quota:
        calls = 0

        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            Quota.calls += 1
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    postings = [post(i, f"Data Specialist {i}") for i in range(130)]
    result = RelevanceFilter(Quota(), batch_size=60).run(postings, VARIANTS, ROLE)
    assert Quota.calls == 4  # first batch: 1 try + 3 quota retries; batches 2 and 3 skipped
    assert len(result.relevant) == 130 and result.stats["kept_unverified"] == 130


def test_missing_and_invented_indexes_fall_back_to_keeping_the_posting():
    def partial(text):
        return TitleVerdicts(verdicts=[
            TitleVerdict(index=1, relevant=False, reason="different job"),
            TitleVerdict(index=1, relevant=True, reason="duplicate number is ignored"),
            TitleVerdict(index=99, relevant=False, reason="invented number is ignored"),
        ])

    postings = [post(1, "Data Engineer"), post(2, "Data Specialist")]
    result = RelevanceFilter(RelLLM(partial)).run(postings, VARIANTS, ROLE)
    assert [p["id"] for p in result.relevant] == ["id2"]  # 2 had no verdict -> kept
    assert result.verdicts["data specialist"]["source"] == "fallback"
    assert [e["id"] for e in result.exclusions] == ["id1"]


def test_malformed_output_is_retried_then_kept():
    class Broken:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            raise ValueError("not valid json")

    result = RelevanceFilter(Broken()).run([post(1, "Data Engineer")], VARIANTS, ROLE)
    assert len(result.relevant) == 1 and result.stats["kept_unverified"] == 1


def test_empty_input_makes_no_calls():
    llm = RelLLM(verdicts_for(lambda t: True))
    result = RelevanceFilter(llm).run([], VARIANTS, ROLE)
    assert result.relevant == [] and llm.prompts == []


def test_cached_file_is_plain_json_with_only_model_verdicts(tmp_path):
    RelevanceFilter(RelLLM(verdicts_for(lambda t: False, reason="cooking job")), cache_dir=tmp_path).run(
        [post(1, "Data Engineer")], VARIANTS, ROLE)
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text()) == {"data engineer": {"relevant": False, "reason": "cooking job"}}
