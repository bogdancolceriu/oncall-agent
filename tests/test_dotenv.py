"""The .env loader copes with the files Windows shells write."""

import os

from oncall_agent.cli import load_dotenv


def test_utf16_and_export_lines(tmp_path, monkeypatch):
    monkeypatch.delenv("ONCALL_TEST_KEY", raising=False)
    monkeypatch.delenv("ONCALL_TEST_OTHER", raising=False)
    env = tmp_path / ".env"
    env.write_text("ONCALL_TEST_KEY=abc123 \r\nexport ONCALL_TEST_OTHER='x y'\r\n# comment\r\n", encoding="utf-16")
    load_dotenv(env)
    assert os.environ["ONCALL_TEST_KEY"] == "abc123"
    assert os.environ["ONCALL_TEST_OTHER"] == "x y"
