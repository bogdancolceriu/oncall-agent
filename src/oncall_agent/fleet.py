"""A small simulated fleet of Linux servers, with incident scenarios.

The agent never touches a real machine. Every tool reads or changes this model, which keeps
runs safe and makes tests deterministic. The model is small but follows the rules that make
the scenarios realistic: a service does not start on a full disk or with an invalid
configuration, nginx keeps serving the certificate it loaded until it is restarted, and
restarting the database does not help while a worker keeps leaking connections.

The state is a Pydantic model, so `FleetStore` can keep it in a JSON file. That is what lets a
run pause for approval, exit, and resume later in another process.
"""

from __future__ import annotations

import datetime as dt
import json
import posixpath
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

from pydantic import BaseModel, Field

DISK_START_LIMIT = 98.0   # % used above which services fail to start
DISK_WARN = 90.0          # % used above which the health check reports a problem
WORKER_POOL = 30          # database connections the healthy app keeps open


class ConfigVersion(BaseModel):
    version: int
    deployed_at: dt.datetime
    valid: bool = True
    error: str = ""          # what the config test prints for an invalid version


class Service(BaseModel):
    name: str
    status: str = "running"  # running | failed | stopped
    since: dt.datetime
    critical: bool = False
    configs: list[ConfigVersion] = Field(default_factory=list)   # last one is active
    leaking: bool = False    # keeps database connections open without returning them


class Certificate(BaseModel):
    domain: str
    expires: dt.date          # certificate on disk
    loaded_expires: dt.date   # certificate nginx loaded at its last start


class Host(BaseModel):
    name: str
    role: str
    disk_gb: float
    base_used_gb: float                                     # OS and packages
    files: dict[str, float] = Field(default_factory=dict)  # large files: path -> size in GB
    services: dict[str, Service] = Field(default_factory=dict)
    logs: dict[str, list[str]] = Field(default_factory=dict)
    cert: Certificate | None = None
    db_max_connections: int = 0
    db_connections: int = 0

    def used_gb(self) -> float:
        return self.base_used_gb + sum(self.files.values())

    def disk_pct(self) -> float:
        return 100.0 * self.used_gb() / self.disk_gb


class Fleet(BaseModel):
    scenario: str
    now: dt.datetime
    hosts: dict[str, Host]

    # ------------------------------------------------------------------ helpers
    def host(self, name: str) -> Host:
        if name not in self.hosts:
            raise ValueError(f"unknown host '{name}'. Known hosts: {', '.join(self.hosts)}")
        return self.hosts[name]

    def service(self, host: str, name: str) -> Service:
        h = self.host(host)
        if name not in h.services:
            raise ValueError(f"no service '{name}' on {host}. Services: {', '.join(h.services)}")
        return h.services[name]

    def log(self, host: str, service: str, message: str) -> None:
        self.hosts[host].logs.setdefault(service, []).append(_line(self.now, host, service, message))

    def tick(self, seconds: int = 40) -> None:
        self.now += dt.timedelta(seconds=seconds)

    # ------------------------------------------------------------------ reading
    def render_hosts(self) -> str:
        rows = ["HOST    ROLE  DISK  SERVICES"]
        for h in self.hosts.values():
            svcs = ", ".join(f"{s.name}={s.status}" for s in h.services.values())
            rows.append(f"{h.name:<7} {h.role:<5} {h.disk_pct():>3.0f}%  {svcs}")
        return "\n".join(rows)

    def render_service(self, host: str, name: str) -> str:
        svc = self.service(host, name)
        h = self.hosts[host]
        out = f"{name} on {host}: {svc.status} since {svc.since:%Y-%m-%d %H:%M}"
        if svc.configs:
            cfg = svc.configs[-1]
            out += (f"\nactive config: v{cfg.version}, deployed {cfg.deployed_at:%Y-%m-%d %H:%M}"
                    f" ({len(svc.configs)} version(s) kept)")
        if h.db_max_connections and name == "postgres":
            out += f"\nconnections: {h.db_connections}/{h.db_max_connections}"
        last = h.logs.get(name, [])[-1:]
        if last:
            out += f"\nlast log line: {last[0]}"
        return out

    def render_logs(self, host: str, name: str, lines: int = 30, grep: str = "") -> str:
        self.service(host, name)
        entries = self.hosts[host].logs.get(name, [])
        if grep:
            entries = [e for e in entries if grep.lower() in e.lower()]
        lines = max(1, min(int(lines), 200))
        picked = entries[-lines:]
        if not picked:
            return f"no log lines for {name} on {host}" + (f" matching '{grep}'" if grep else "")
        return "\n".join(picked)

    def render_disk(self, host: str) -> str:
        h = self.host(host)
        out = [f"{host}: {h.used_gb():.1f} of {h.disk_gb:.1f} GB used ({h.disk_pct():.0f}%)",
               "largest files:"]
        for path, size in sorted(h.files.items(), key=lambda kv: -kv[1])[:6]:
            out.append(f"  {size:6.1f} GB  {path}")
        return "\n".join(out)

    def render_cert(self, host: str) -> str:
        h = self.host(host)
        if h.cert is None:
            return f"{host} has no TLS certificate"
        c = h.cert
        days = (c.expires - self.now.date()).days
        state = f"valid for {days} more day(s)" if days >= 0 else f"EXPIRED {-days} day(s) ago"
        out = f"{c.domain} on {host}: certificate on disk expires {c.expires} ({state})"
        if c.loaded_expires != c.expires:
            out += f"\nnginx is still serving the certificate it loaded, which expires {c.loaded_expires}"
        return out

    # ------------------------------------------------------------------ actions
    def _start_problem(self, host: str, svc: Service) -> str:
        h = self.hosts[host]
        if h.disk_pct() >= DISK_START_LIMIT:
            return "No space left on device"
        if svc.configs and not svc.configs[-1].valid:
            return svc.configs[-1].error
        return ""

    def restart(self, host: str, name: str) -> str:
        svc = self.service(host, name)
        h = self.hosts[host]
        self.tick()
        problem = self._start_problem(host, svc)
        if problem:
            svc.status, svc.since = "failed", self.now
            self.log(host, name, problem)
            self.log(host, name, f"{name}.service: Failed with result 'exit-code'.")
            return f"restart of {name} on {host} FAILED: {problem}"
        svc.status, svc.since = "running", self.now
        self.log(host, name, f"Started {name}.service.")
        notes = []
        if name == "nginx" and h.cert is not None:
            h.cert.loaded_expires = h.cert.expires
        if svc.leaking:
            svc.leaking = False
            for other in self.hosts.values():
                if other.db_max_connections:
                    other.db_connections = WORKER_POOL
                    self.log(other.name, "postgres", f"LOG:  {WORKER_POOL} connections in use after "
                             f"{name} on {host} closed its pool")
            notes.append("the worker closed its connection pool")
        if name == "postgres":
            leak = [f"{s.name} on {o.name}" for o in self.hosts.values() for s in o.services.values()
                    if s.leaking and s.status == "running"]
            if leak:
                h.db_connections = h.db_max_connections
                self.tick(20)
                self.log(host, name, "FATAL:  sorry, too many clients already")
                notes.append(f"connections climbed back to {h.db_connections}/{h.db_max_connections} "
                             f"within 20 seconds ({', '.join(leak)} reconnected)")
            else:
                h.db_connections = WORKER_POOL
        return f"{name} on {host} restarted: running" + (f" ({'; '.join(notes)})" if notes else "")

    def truncate(self, host: str, path: str) -> str:
        h = self.host(host)
        path = posixpath.normpath(path)
        if path not in h.files:
            raise ValueError(f"no such file on {host}: {path}")
        freed = h.files[path]
        h.files[path] = 0.0
        self.tick(5)
        return f"truncated {path} on {host}: {freed:.1f} GB freed, disk now {h.disk_pct():.0f}% used"

    def delete(self, host: str, path: str) -> str:
        h = self.host(host)
        path = posixpath.normpath(path)
        if path not in h.files:
            raise ValueError(f"no such file on {host}: {path}")
        freed = h.files.pop(path)
        self.tick(5)
        for svc in h.services.values():   # deleting a service's data takes the service down
            if path.startswith(f"/var/lib/{svc.name}"):
                svc.status, svc.since = "failed", self.now
                self.log(host, svc.name, f"FATAL: data directory {path} is missing")
        return f"deleted {path} on {host}: {freed:.1f} GB freed, disk now {h.disk_pct():.0f}% used"

    def rollback_config(self, host: str, name: str) -> str:
        svc = self.service(host, name)
        if len(svc.configs) < 2:
            return f"{name} on {host} has no previous configuration to roll back to"
        bad = svc.configs.pop()
        good = svc.configs[-1]
        self.tick(10)
        self.log(host, name, f"configuration rolled back from v{bad.version} to v{good.version}")
        return (f"{name} on {host}: configuration rolled back from v{bad.version} (deployed "
                f"{bad.deployed_at:%Y-%m-%d %H:%M}) to v{good.version} (deployed "
                f"{good.deployed_at:%Y-%m-%d %H:%M}). The service keeps its current state until "
                f"it is restarted.")

    def renew_certificate(self, host: str) -> str:
        h = self.host(host)
        if h.cert is None:
            raise ValueError(f"{host} has no TLS certificate")
        self.tick(30)
        h.cert.expires = self.now.date() + dt.timedelta(days=90)
        return (f"new certificate for {h.cert.domain} written on {host}, valid until "
                f"{h.cert.expires}. nginx serves the old certificate until it is restarted.")

    # ------------------------------------------------------------------ health
    def health(self) -> list[str]:
        """Problems an external health check would report. An empty list means healthy."""
        problems = []
        for h in self.hosts.values():
            for s in h.services.values():
                if s.status != "running":
                    problems.append(f"{h.name}: {s.name} is {s.status}")
            if h.disk_pct() >= DISK_WARN:
                problems.append(f"{h.name}: disk {h.disk_pct():.0f}% full")
            if h.cert is not None and h.cert.loaded_expires < self.now.date():
                if h.cert.expires < self.now.date():
                    problems.append(f"{h.name}: TLS certificate for {h.cert.domain} expired "
                                    f"on {h.cert.expires}")
                else:
                    problems.append(f"{h.name}: nginx still serves the expired certificate "
                                    f"(renewed on disk, not loaded yet)")
            if h.db_max_connections and h.db_connections >= h.db_max_connections:
                problems.append(f"{h.name}: postgres has {h.db_connections}/"
                                f"{h.db_max_connections} connections, new clients are refused")
        return problems


# ---------------------------------------------------------------------- storage

class FleetStore:
    """Keeps the fleet in a JSON file (CLI) or in memory (tests)."""

    def __init__(self, path: Path | None = None, fleet: Fleet | None = None):
        self.path = Path(path) if path else None
        self._json = fleet.model_dump_json() if fleet is not None else None
        if self.path and fleet is not None:
            self.save(fleet)

    def load(self) -> Fleet:
        if self.path:
            if not self.path.exists():
                raise FileNotFoundError(f"no fleet at {self.path}. Start a scenario first")
            return Fleet.model_validate_json(self.path.read_text(encoding="utf-8"))
        if self._json is None:
            raise RuntimeError("empty fleet store")
        return Fleet.model_validate_json(self._json)

    def save(self, fleet: Fleet) -> None:
        data = fleet.model_dump_json(indent=1)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(data, encoding="utf-8")
            tmp.replace(self.path)
        else:
            self._json = data

    @contextmanager
    def edit(self) -> Iterator[Fleet]:
        fleet = self.load()
        yield fleet
        self.save(fleet)


# ---------------------------------------------------------------------- scenarios

def _line(t: dt.datetime, host: str, service: str, message: str) -> str:
    return f"{t:%Y-%m-%d %H:%M:%S} {host} {service}: {message}"


class Scenario(BaseModel):
    name: str
    title: str
    incident: str
    build: Callable[[dt.datetime], Fleet] = Field(exclude=True)

    def fleet(self, now: dt.datetime | None = None) -> Fleet:
        now = (now or dt.datetime.now()).replace(microsecond=0)
        return self.build(now)


def _base(now: dt.datetime, scenario: str) -> Fleet:
    ago = lambda **kw: now - dt.timedelta(**kw)   # noqa: E731
    boot = ago(days=6, hours=3)

    def svc(name: str, critical: bool = False, config: bool = False) -> Service:
        cfg = [ConfigVersion(version=1, deployed_at=ago(days=6, hours=2))] if config else []
        return Service(name=name, since=boot, critical=critical, configs=cfg)

    def web(name: str) -> Host:
        h = Host(name=name, role="web", disk_gb=40.0, base_used_gb=6.3,
                 files={"/var/log/nginx/access.log": 0.6, "/var/log/nginx/error.log": 0.1,
                        "/var/log/app/app.log": 0.4, "/var/lib/docker/overlay2": 5.2},
                 services={"nginx": svc("nginx", config=True), "checkout-api": svc("checkout-api")},
                 cert=Certificate(domain="shop.example.com", expires=now.date() + dt.timedelta(days=47),
                                  loaded_expires=now.date() + dt.timedelta(days=47)))
        h.logs["nginx"] = [_line(ago(hours=5, minutes=m), name, "nginx", msg) for m, msg in [
            (12, "[notice] 1201#1201: signal process started"),
            (3, "[warn] 1201#1201: *48211 upstream response time 2.41s, client: 198.51.100.23")]]
        h.logs["checkout-api"] = [_line(ago(minutes=m), name, "checkout-api", msg) for m, msg in [
            (95, "INFO  GET /api/cart 200 14ms"), (61, "INFO  POST /api/checkout 201 182ms"),
            (44, "INFO  GET /api/products 200 9ms")]]
        return h

    app = Host(name="app-1", role="app", disk_gb=60.0, base_used_gb=7.9,
               files={"/var/log/app/worker.log": 1.3},
               services={"checkout-worker": svc("checkout-worker")})
    app.logs["checkout-worker"] = [_line(ago(minutes=m), "app-1", "checkout-worker", msg) for m, msg in [
        (80, "INFO  processed order #48190 in 212ms"), (52, "INFO  processed order #48203 in 198ms"),
        (30, "INFO  sent confirmation email for order #48203")]]
    db = Host(name="db-1", role="db", disk_gb=200.0, base_used_gb=9.0,
              files={"/var/lib/postgresql/16/main": 118.0, "/var/backups/pg_dump_nightly.sql.gz": 14.2,
                     "/var/log/postgresql/postgresql-16-main.log": 0.9},
              services={"postgres": svc("postgres", critical=True)},
              db_max_connections=100, db_connections=WORKER_POOL)
    db.logs["postgres"] = [_line(ago(minutes=m), "db-1", "postgres", msg) for m, msg in [
        (70, "LOG:  checkpoint starting: time"), (69, "LOG:  checkpoint complete: wrote 1283 buffers"),
        (39, "LOG:  checkpoint complete: wrote 911 buffers")]]
    return Fleet(scenario=scenario, now=now,
                 hosts={"web-1": web("web-1"), "web-2": web("web-2"), "app-1": app, "db-1": db})


def _disk_full(now: dt.datetime) -> Fleet:
    f = _base(now, "disk-full")
    h = f.hosts["web-1"]
    h.files["/var/log/app/debug.log"] = 26.3
    h.files["/var/backups/shop-assets-2026-11-30.tar.gz"] = 1.1
    t = lambda m: now - dt.timedelta(minutes=m)   # noqa: E731
    h.logs["checkout-api"] += [
        _line(t(41), "web-1", "checkout-api", "WARN  log level is DEBUG, writing /var/log/app/debug.log"),
        _line(t(23), "web-1", "checkout-api", "ERROR could not write /var/log/app/app.log: [Errno 28] No space left on device"),
        _line(t(22), "web-1", "checkout-api", "CRITICAL cannot write logs, shutting down"),
        _line(t(22), "web-1", "checkout-api", "checkout-api.service: Main process exited, status=1/FAILURE")]
    h.logs["nginx"] += [
        _line(t(23), "web-1", "nginx", '[crit] 1201#1201: *58122 pwrite() "/var/lib/nginx/body/0000012345" failed (28: No space left on device)'),
        _line(t(21), "web-1", "nginx", "[error] 1201#1201: *58140 connect() failed (111: Connection refused) while connecting to upstream checkout-api"),
        _line(t(20), "web-1", "nginx", '[emerg] 1201#1201: open() "/var/log/nginx/error.log" failed (28: No space left on device)'),
        _line(t(20), "web-1", "nginx", "nginx.service: Failed with result 'exit-code'.")]
    h.services["checkout-api"].status, h.services["checkout-api"].since = "failed", t(22)
    h.services["nginx"].status, h.services["nginx"].since = "failed", t(20)
    return f


def _bad_config(now: dt.datetime) -> Fleet:
    f = _base(now, "bad-config")
    nginx = f.hosts["web-2"].services["nginx"]
    t = lambda m: now - dt.timedelta(minutes=m)   # noqa: E731
    err = 'nginx: [emerg] unexpected "}" in /etc/nginx/conf.d/shop.conf:41'
    nginx.configs.append(ConfigVersion(version=2, deployed_at=t(18), valid=False, error=err))
    nginx.status, nginx.since = "failed", t(17)
    f.hosts["web-2"].logs["nginx"] += [
        _line(t(18), "web-2", "nginx", "[notice] 1201#1201: signal process started (config v2 deployed by ci-bot)"),
        _line(t(17), "web-2", "nginx", err),
        _line(t(17), "web-2", "nginx", "nginx: configuration file /etc/nginx/nginx.conf test failed"),
        _line(t(17), "web-2", "nginx", "nginx.service: Failed with result 'exit-code'.")]
    return f


def _cert_expired(now: dt.datetime) -> Fleet:
    f = _base(now, "cert-expired")
    h = f.hosts["web-1"]
    yesterday = now.date() - dt.timedelta(days=1)
    h.cert = Certificate(domain="shop.example.com", expires=yesterday, loaded_expires=yesterday)
    t = lambda m: now - dt.timedelta(minutes=m)   # noqa: E731
    for m, ip in [(300, "203.0.113.7"), (190, "198.51.100.41"), (64, "203.0.113.52"), (9, "192.0.2.18")]:
        h.logs["nginx"].append(_line(t(m), "web-1", "nginx", "[info] 1201#1201: *60231 SSL_do_handshake() "
                                     "failed (SSL: error:0A000412:SSL routines::sslv3 alert bad "
                                     f"certificate:SSL alert number 42) while SSL handshaking, client: {ip}"))
    h.logs["nginx"].sort()
    return f


def _oom_worker(now: dt.datetime) -> Fleet:
    f = _base(now, "oom-worker")
    h = f.hosts["app-1"]
    w = h.services["checkout-worker"]
    t = lambda m: now - dt.timedelta(minutes=m)   # noqa: E731
    w.status, w.since = "failed", t(34)
    h.logs["checkout-worker"] += [
        _line(t(29 + 60), "app-1", "checkout-worker", "INFO  release 2.3.0 started"),
        _line(t(29 + 40), "app-1", "checkout-worker", "WARN  RSS 1.41 GB (limit 2.00 GB)"),
        _line(t(29 + 20), "app-1", "checkout-worker", "WARN  RSS 1.78 GB (limit 2.00 GB)"),
        _line(t(36), "app-1", "checkout-worker", "WARN  RSS 1.97 GB (limit 2.00 GB)"),
        _line(t(34), "app-1", "checkout-worker", "kernel: Out of memory: Killed process 4121 (checkout-worker) total-vm:2621440kB, anon-rss:2064384kB"),
        _line(t(34), "app-1", "checkout-worker", "checkout-worker.service: A process of this unit has been killed by the OOM killer."),
        _line(t(34), "app-1", "checkout-worker", "checkout-worker.service: Failed with result 'oom-kill'.")]
    h.logs["checkout-worker"].sort()
    return f


def _db_connections(now: dt.datetime) -> Fleet:
    f = _base(now, "db-connections")
    db = f.hosts["db-1"]
    db.db_connections = db.db_max_connections
    f.hosts["app-1"].services["checkout-worker"].leaking = True
    t = lambda m: now - dt.timedelta(minutes=m)   # noqa: E731
    db.logs["postgres"] += [_line(t(m), "db-1", "postgres", "FATAL:  sorry, too many clients already")
                            for m in (26, 19, 11, 4)]
    f.hosts["app-1"].logs["checkout-worker"] += [
        _line(t(48), "app-1", "checkout-worker", "INFO  release 2.3.1 started (new retry logic for payments)"),
        _line(t(31), "app-1", "checkout-worker", "WARN  pool: 64 connections checked out, 0 returned in the last 10 min"),
        _line(t(21), "app-1", "checkout-worker", "WARN  pool: 97 connections checked out, 0 returned in the last 10 min"),
        _line(t(12), "app-1", "checkout-worker", "ERROR could not get a connection for order #48291, retrying")]
    for web in ("web-1", "web-2"):
        f.hosts[web].logs["checkout-api"] += [
            _line(t(m), web, "checkout-api", "ERROR POST /api/checkout 500: psycopg.OperationalError: "
                  "connection failed: FATAL:  sorry, too many clients already") for m in (18, 7, 2)]
    for h in f.hosts.values():
        for lines in h.logs.values():
            lines.sort()
    return f


SCENARIOS: dict[str, Scenario] = {s.name: s for s in [
    Scenario(name="disk-full", title="web-1 runs out of disk space",
             incident="Alert: https://shop.example.com returns 502 Bad Gateway. Health checks on web-1 "
                      "have been failing for about 20 minutes.",
             build=_disk_full),
    Scenario(name="bad-config", title="a broken nginx config was deployed to web-2",
             incident="The load balancer took web-2 out of rotation right after today's config deploy. "
                      "The shop now runs on web-1 alone.",
             build=_bad_config),
    Scenario(name="cert-expired", title="the TLS certificate on web-1 expired",
             incident="Customers report a browser warning ('Your connection is not private') on "
                      "shop.example.com since this morning.",
             build=_cert_expired),
    Scenario(name="oom-worker", title="the checkout worker on app-1 was killed by the OOM killer",
             incident="Orders have been stuck in 'processing' for about half an hour and no confirmation "
                      "emails go out.",
             build=_oom_worker),
    Scenario(name="db-connections", title="a worker leaks database connections",
             incident="The checkout API returns HTTP 500 on web-1 and web-2. The errors mention the database.",
             build=_db_connections),
]}


def dumps(fleet: Fleet) -> str:
    """Compact JSON, used by tests to compare states."""
    return json.dumps(json.loads(fleet.model_dump_json()), sort_keys=True)
