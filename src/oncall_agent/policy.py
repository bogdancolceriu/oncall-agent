"""Which tool calls run on their own, which wait for a human, and which never run.

Three outcomes, as in Claude Code's permission settings:

    allow  read-only calls, run without review
    ask    calls that change the system, run only after an operator approves them
    deny   calls the agent may never make (system paths, service data, unknown tools);
           the operator is not even asked

The rules look at the arguments, not only at the tool name: deleting a rotated log and deleting
the database's data directory are the same tool with very different risk. The policy is a pure
function of (tool, arguments), so it can be tested on its own and re-checked at any point,
which the graph does twice: when the call is reviewed and again right before it runs.
"""

from __future__ import annotations

import posixpath
from dataclasses import dataclass
from enum import Enum

from .tools import READ_ONLY_TOOLS, WRITE_TOOLS


class Decision(str, Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    risk: str      # none | low | medium | high
    reason: str


PROTECTED_PREFIXES = ("/etc", "/var/lib", "/boot", "/usr", "/bin", "/sbin", "/lib", "/root",
                      "/home", "/opt", "/srv", "/dev", "/proc", "/sys")
SCRATCH_PREFIXES = ("/var/log", "/tmp", "/var/tmp")
BACKUP_PREFIXES = ("/var/backups",)
CRITICAL_SERVICES = frozenset({"postgres", "mysql", "etcd"})


def _under(path: str, prefixes: tuple[str, ...]) -> str | None:
    for p in prefixes:
        if path == p or path.startswith(p + "/"):
            return p
    return None


def _check_path(raw: object) -> tuple[str | None, str]:
    """Normalized path, or (None, reason) when the path itself is unacceptable."""
    if not isinstance(raw, str) or not raw:
        return None, "missing path"
    if not raw.startswith("/"):
        return None, "path must be absolute"
    if any(c in raw for c in "*?[]{}~$`;|&<>\n"):
        return None, "wildcards and shell characters are not allowed in paths"
    if ".." in raw.split("/"):
        return None, "'..' is not allowed in paths"
    return posixpath.normpath(raw), ""


@dataclass(frozen=True)
class Policy:
    read_only: bool = False   # incident review mode: no change is allowed at all

    def evaluate(self, tool: str, args: dict) -> Verdict:
        if tool in READ_ONLY_TOOLS:
            return Verdict(Decision.ALLOW, "none", "read-only")
        if tool not in WRITE_TOOLS:
            return Verdict(Decision.DENY, "high", f"unknown tool '{tool}'")
        if self.read_only:
            return Verdict(Decision.DENY, "high", "read-only mode: no changes are allowed")

        host = args.get("host", "?")
        if tool in ("truncate_file", "delete_file"):
            path, problem = _check_path(args.get("path"))
            if path is None:
                return Verdict(Decision.DENY, "high", problem)
            if path == "/" or _under(path, PROTECTED_PREFIXES):
                where = _under(path, PROTECTED_PREFIXES) or "/"
                return Verdict(Decision.DENY, "high",
                               f"{path} is under {where}, which holds system files or service data")
            if _under(path, SCRATCH_PREFIXES):
                if tool == "truncate_file":
                    return Verdict(Decision.ASK, "low", f"empties {path} on {host} but keeps the file")
                return Verdict(Decision.ASK, "medium", f"deletes {path} on {host}")
            if _under(path, BACKUP_PREFIXES):
                return Verdict(Decision.ASK, "high",
                               f"destroys the backup {path} on {host}, which cannot be recovered")
            return Verdict(Decision.DENY, "high", "only files under /var/log, /tmp, /var/tmp or "
                                                  "/var/backups may be changed")
        service = args.get("service", "?")
        if tool == "restart_service":
            if service in CRITICAL_SERVICES:
                return Verdict(Decision.ASK, "high",
                               f"restarting {service} on {host} drops every open connection")
            return Verdict(Decision.ASK, "medium", f"{service} on {host} is down for a few seconds")
        if tool == "rollback_config":
            return Verdict(Decision.ASK, "medium",
                           f"switches {service} on {host} back to its previous configuration")
        if tool == "renew_certificate":
            return Verdict(Decision.ASK, "low", f"requests a new TLS certificate for {host}")
        return Verdict(Decision.DENY, "high", f"no rule for '{tool}'")   # a new tool needs a rule
