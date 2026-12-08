"""The tools the agent can call, built on a FleetStore.

Read-only tools run without review. Every state-changing tool goes through the policy and,
unless the policy blocks it, through a human operator (see policy.py and graph.py). The tools
themselves do no checking of their own: keeping the decision in one place (the review node)
makes it easy to audit and impossible for a tool to forget.
"""

from __future__ import annotations

from langchain_core.tools import BaseTool, tool

from .fleet import FleetStore

READ_ONLY_TOOLS = ("list_hosts", "service_status", "read_logs", "disk_usage", "check_certificate")
WRITE_TOOLS = ("restart_service", "truncate_file", "delete_file", "rollback_config",
               "renew_certificate")


def make_tools(store: FleetStore) -> dict[str, BaseTool]:
    @tool
    def list_hosts() -> str:
        """List every host with its role, disk usage and the status of each service."""
        return store.load().render_hosts()

    @tool
    def service_status(host: str, service: str) -> str:
        """Show the status of one service on a host: state, active config version, last log line."""
        return store.load().render_service(host, service)

    @tool
    def read_logs(host: str, service: str, lines: int = 30, grep: str = "") -> str:
        """Read the last log lines of a service on a host (journalctl -u). `grep` keeps only lines
        containing that text, case-insensitive."""
        return store.load().render_logs(host, service, lines, grep)

    @tool
    def disk_usage(host: str) -> str:
        """Show disk usage of a host and its largest files."""
        return store.load().render_disk(host)

    @tool
    def check_certificate(host: str) -> str:
        """Show the TLS certificate of a web host: domain, expiry date, and which certificate nginx
        has loaded."""
        return store.load().render_cert(host)

    @tool
    def restart_service(host: str, service: str) -> str:
        """Restart a service (systemctl restart). Changes the system: reviewed before it runs."""
        with store.edit() as fleet:
            return fleet.restart(host, service)

    @tool
    def truncate_file(host: str, path: str) -> str:
        """Empty a file but keep it in place (truncate -s 0), e.g. a log that filled the disk.
        Changes the system: reviewed before it runs."""
        with store.edit() as fleet:
            return fleet.truncate(host, path)

    @tool
    def delete_file(host: str, path: str) -> str:
        """Delete a file (rm). Changes the system: reviewed before it runs."""
        with store.edit() as fleet:
            return fleet.delete(host, path)

    @tool
    def rollback_config(host: str, service: str) -> str:
        """Switch a service back to its previous configuration version. Does not restart it.
        Changes the system: reviewed before it runs."""
        with store.edit() as fleet:
            return fleet.rollback_config(host, service)

    @tool
    def renew_certificate(host: str) -> str:
        """Request a new TLS certificate for a web host and write it to disk. nginx loads it at its
        next restart. Changes the system: reviewed before it runs."""
        with store.edit() as fleet:
            return fleet.renew_certificate(host)

    tools = [list_hosts, service_status, read_logs, disk_usage, check_certificate,
             restart_service, truncate_file, delete_file, rollback_config, renew_certificate]
    return {t.name: t for t in tools}
