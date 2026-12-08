"""The command line, end to end: run, stop at the approval, resume from disk, inspect."""

import pytest

import oncall_agent.models
from oncall_agent.cli import main
from scripted_model import ScriptedChatModel, ai

FIX = [("truncate_file", {"host": "web-1", "path": "/var/log/app/debug.log"}),
       ("restart_service", {"host": "web-1", "service": "nginx"}),
       ("restart_service", {"host": "web-1", "service": "checkout-api"})]


@pytest.fixture
def model(monkeypatch):
    m = ScriptedChatModel(turns=[ai("", ("disk_usage", {"host": "web-1"})),
                                 ai("debug.log filled the disk.", *FIX),
                                 ai("Root cause: debug.log. Truncated it and restarted the services.")])
    monkeypatch.setattr(oncall_agent.models, "make_model", lambda spec=None: m)
    return m


def test_run_no_wait_then_resume_from_disk(tmp_path, model, capsys):
    home = str(tmp_path / "state")
    assert main(["--home", home, "run", "disk-full", "--no-wait"]) == 0
    out = capsys.readouterr().out
    assert "APPROVAL NEEDED" in out and "oncall-agent resume --thread disk-full-" in out
    assert main(["--home", home, "resume", "--yes"]) == 0          # a new graph, state from SQLite
    out = capsys.readouterr().out
    assert "RESULT: resolved" in out and "3 approved" in out
    assert main(["--home", home, "audit"]) == 0
    audit = capsys.readouterr().out
    assert audit.count("approved by auto") == 3
    assert main(["--home", home, "memory"]) == 0
    assert "1 memory," in capsys.readouterr().out
    assert main(["--home", home, "resume"]) == 0
    assert "already finished" in capsys.readouterr().out


def test_interactive_reject_and_edit(tmp_path, monkeypatch, capsys):
    m = ScriptedChatModel(turns=[
        ai("Delete the backup and the app log.",
           ("delete_file", {"host": "web-1", "path": "/var/backups/shop-assets-2026-11-30.tar.gz"}),
           ("truncate_file", {"host": "web-1", "path": "/var/log/app/app.log"})),
        ai("", *FIX[1:]),
        ai("Done.")])
    monkeypatch.setattr(oncall_agent.models, "make_model", lambda spec=None: m)
    answers = iter(["r", "keep backups", "e", '{"host": "web-1", "path": "/var/log/app/debug.log"}',
                    "the debug log is the big file", "a", "a"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert main(["--home", str(tmp_path), "run", "disk-full"]) == 0
    out = capsys.readouterr().out
    assert "rejected delete_file" in out and "edited truncate_file" in out
    assert "RESULT: resolved" in out


def test_missing_api_key_gives_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ONCALL_MODEL", raising=False)
    monkeypatch.chdir(tmp_path)                                   # no .env here
    pytest.importorskip("langchain_google_genai")
    with pytest.raises(SystemExit, match="GOOGLE_API_KEY"):
        main(["run", "disk-full"])


def test_scenarios_and_reset(tmp_path, capsys):
    assert main(["--home", str(tmp_path), "scenarios"]) == 0
    assert "db-connections" in capsys.readouterr().out
    assert main(["--home", str(tmp_path), "reset", "--all"]) == 0
