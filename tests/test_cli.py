"""CLI behaviour with a fake graph: no network, no API key."""
import json
import pytest

from scout import cli
from tests.brief_fixture import engineer_check, make_graph


def test_answers_are_consumed_in_order_then_prompt(monkeypatch):
    graph, _ = make_graph(check=engineer_check)
    st = cli.run("Engineer", "Texas", graph=graph, answers=["Software engineer in Austin"])
    assert st["brief"]["run_notes"]["questions_asked"][0]["answer"] == "Software engineer in Austin"


def test_eof_without_answer_raises_clarification_needed():
    graph, _ = make_graph(check=engineer_check)
    def eof(prompt):
        raise EOFError
    with pytest.raises(cli.ClarificationNeeded):
        cli.run("Engineer", "Texas", graph=graph, input_fn=eof)


def _patch(monkeypatch, **kw):
    graph, _ = make_graph(**kw)
    monkeypatch.setattr(cli, "build_graph", lambda: graph)


def test_main_writes_files(monkeypatch, tmp_path, capsys):
    _patch(monkeypatch)
    out = tmp_path / "output" / "r"
    assert cli.main(["Data Analyst", "Bangalore", "--out", str(out)]) == 0
    assert json.loads((out / "brief.json").read_text(encoding="utf-8"))["status"] == "ok"
    assert (out / "brief.md").read_text(encoding="utf-8").startswith("# ")
    assert "Wrote" in capsys.readouterr().out


def test_samples_folder_refused_without_aggregate_only(monkeypatch, tmp_path, capsys):
    _patch(monkeypatch)
    assert cli.main(["Data Analyst", "Bangalore", "--out", str(tmp_path / "samples" / "x")]) == 2
    assert not (tmp_path / "samples").exists()


def test_aggregate_only_output_has_no_leaks(monkeypatch, tmp_path):
    from tests.brief_fixture import LEAK_TOKENS
    _patch(monkeypatch)
    out = tmp_path / "samples" / "x"
    assert cli.main(["Data Analyst", "Bangalore", "--out", str(out), "--aggregate-only"]) == 0
    blob = (out / "brief.json").read_text(encoding="utf-8") + (out / "brief.md").read_text(encoding="utf-8")
    assert [t for t in LEAK_TOKENS if t in blob] == []


def test_clarification_via_answer_flag_end_to_end(monkeypatch, tmp_path):
    _patch(monkeypatch, check=engineer_check)
    out = tmp_path / "o"
    assert cli.main(["Engineer", "Texas", "--answer", "Software engineer in Austin", "--out", str(out)]) == 0
    assert (out / "brief.json").exists()


def test_missing_answer_exits_5(monkeypatch, capsys):
    _patch(monkeypatch, check=engineer_check)
    real_run = cli.run

    def eof(prompt):
        raise EOFError
    monkeypatch.setattr(cli, "run", lambda *a, **k: real_run(*a, input_fn=eof, **k))
    assert cli.main(["Engineer", "Texas"]) == 5


def test_failed_run_exit_code_and_files(monkeypatch, tmp_path):
    from tests.fakes import empty
    _patch(monkeypatch, handler=lambda n, a: empty())
    out = tmp_path / "o"
    assert cli.main(["Data Analyst", "Bangalore", "--out", str(out)]) == 1
    assert json.loads((out / "brief.json").read_text(encoding="utf-8"))["status"] == "failed"
