"""Same input + same clock => identical bytes. Goldens come from a fixed-clock fixture.

Regenerate deliberately:  python -m tests.test_brief_determinism --write
"""
import inspect
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import scout.brief as brief_module
from scout.brief import brief_json, build_brief, render_markdown, write_brief_files
from tests.brief_fixture import CLOCK, run_state

GOLDEN = Path(__file__).parent / "golden"
NOW = CLOCK()


def outputs() -> dict[str, str]:
    st = run_state()
    local, agg = build_brief(st, NOW), build_brief(st, NOW, aggregate_only=True)
    failed = build_brief({"role": "Data Analyst", "location": "Bangalore", "fatal_error": "No postings found."}, NOW)
    return {
        "brief_local.json": brief_json(local), "brief_local.md": render_markdown(local) + "\n",
        "brief_aggregate.json": brief_json(agg), "brief_aggregate.md": render_markdown(agg) + "\n",
        "brief_failed.json": brief_json(failed),
    }


def test_goldens_match():
    for name, text in outputs().items():
        assert (GOLDEN / name).read_bytes().decode("utf-8") == text, name


def test_two_runs_give_identical_output():
    assert outputs() == outputs()


def test_clock_only_changes_generated_at_and_as_of():
    st = run_state()
    a = json.loads(brief_json(build_brief(st, NOW)))
    b = json.loads(brief_json(build_brief(st, NOW + timedelta(days=3))))
    assert a["generated_at"] != b["generated_at"]
    a.pop("generated_at"); b.pop("generated_at")
    assert a == b or _only_as_of_differs(a, b)


def _only_as_of_differs(a, b):
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if k != "as_of"}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o
    return strip(a) == strip(b)


def test_brief_module_never_reads_the_wall_clock():
    src = inspect.getsource(brief_module)
    assert "datetime.now" not in src and "utcnow" not in src and "time.time" not in src


def test_default_node_clock_is_timezone_aware_utc():
    from scout.graph import build_graph  # noqa: F401  (production path uses the real clock)
    from scout.nodes import ScoutNodes
    sig = inspect.signature(ScoutNodes.__init__)
    assert "clock" in sig.parameters
    before = datetime.now(timezone.utc).replace(microsecond=0)
    st = run_state(clock=None, thread="real")
    after = datetime.now(timezone.utc)
    stamp = datetime.fromisoformat(st["brief"]["generated_at"].replace("Z", "+00:00"))
    assert stamp.tzinfo is not None and before <= stamp <= after


def test_written_files_are_utf8_lf(tmp_path):
    st = run_state()
    b = build_brief(st, NOW)
    paths = write_brief_files(tmp_path / "o", b.model_dump(mode="json"), render_markdown(b))
    for p in paths:
        data = p.read_bytes()
        assert b"\r" not in data and data.endswith(b"\n")
        data.decode("utf-8")
    assert json.loads(paths[0].read_text(encoding="utf-8"))["status"] == "ok"


def test_json_key_order_starts_with_summary_fields():
    keys = list(json.loads(brief_json(build_brief(run_state(), NOW))))
    assert keys.index("summary") < keys.index("insights") < keys.index("recommendations") < keys.index("hiring_outlook") < keys.index("run_notes")


if __name__ == "__main__":
    if "--write" in sys.argv:
        GOLDEN.mkdir(exist_ok=True)
        for name, text in outputs().items():
            with open(GOLDEN / name, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
        print("goldens written")
