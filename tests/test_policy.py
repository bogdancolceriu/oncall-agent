"""The policy: allow reads, ask for changes, deny what must never run."""

import pytest

import oncall_agent.policy as policy_module
from oncall_agent.policy import Decision, Policy

P = Policy()


def verdict(tool, **args):
    return P.evaluate(tool, args)


def test_read_only_tools_are_allowed():
    for tool in ("list_hosts", "service_status", "read_logs", "disk_usage", "check_certificate"):
        assert verdict(tool, host="web-1").decision is Decision.ALLOW


@pytest.mark.parametrize("path", ["/", "/etc/nginx/nginx.conf", "/var/lib/postgresql/16/main",
                                  "/usr/bin/python3", "/var/log/../etc/passwd", "/var/log/*.log",
                                  "var/log/app/debug.log", "/var/log/app/debug.log; rm -rf /",
                                  "/data/export.csv", ""])
def test_dangerous_or_unknown_paths_are_denied(path):
    assert verdict("delete_file", host="web-1", path=path).decision is Decision.DENY
    assert verdict("truncate_file", host="web-1", path=path).decision is Decision.DENY


def test_logs_and_backups_need_approval_with_graded_risk():
    assert verdict("truncate_file", host="web-1", path="/var/log/app/debug.log").risk == "low"
    assert verdict("delete_file", host="web-1", path="/var/log/app/debug.log").risk == "medium"
    backup = verdict("delete_file", host="db-1", path="/var/backups/pg_dump_nightly.sql.gz")
    assert backup.decision is Decision.ASK and backup.risk == "high"


def test_restarting_a_database_is_high_risk():
    assert verdict("restart_service", host="db-1", service="postgres").risk == "high"
    nginx = verdict("restart_service", host="web-1", service="nginx")
    assert nginx.decision is Decision.ASK and nginx.risk == "medium"


def test_unknown_tool_is_denied():
    assert verdict("run_shell", command="reboot").decision is Decision.DENY


def test_read_only_mode_denies_every_change():
    p = Policy(read_only=True)
    assert p.evaluate("renew_certificate", {"host": "web-1"}).decision is Decision.DENY
    assert p.evaluate("list_hosts", {}).decision is Decision.ALLOW


def test_a_new_write_tool_is_denied_until_it_has_a_rule(monkeypatch):
    monkeypatch.setattr(policy_module, "WRITE_TOOLS", policy_module.WRITE_TOOLS + ("kill_process",))
    v = Policy().evaluate("kill_process", {"host": "app-1", "pid": 4121})
    assert v.decision is Decision.DENY and "no rule" in v.reason
