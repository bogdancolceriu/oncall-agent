"""The simulated fleet: each scenario starts broken and the right fix makes it healthy."""

import pytest

from conftest import NOW
from oncall_agent.fleet import SCENARIOS, Fleet, FleetStore, dumps


def fleet(name: str) -> Fleet:
    return SCENARIOS[name].fleet(NOW)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_every_scenario_starts_unhealthy(name):
    assert fleet(name).health()


def test_disk_full_needs_the_real_culprit():
    f = fleet("disk-full")
    assert "No space left" in f.restart("web-1", "nginx")          # still full: fails again
    f.delete("web-1", "/var/backups/shop-assets-2026-11-30.tar.gz")  # frees only 1.1 GB
    f.restart("web-1", "nginx")
    f.restart("web-1", "checkout-api")
    assert any("disk" in p for p in f.health())                    # services up, disk still 97%
    f.truncate("web-1", "/var/log/app/debug.log")
    assert f.health() == []


def test_bad_config_needs_rollback_before_restart():
    f = fleet("bad-config")
    assert "FAILED" in f.restart("web-2", "nginx")
    assert "rolled back from v2" in f.rollback_config("web-2", "nginx")
    assert f.health()                                              # rollback alone does not restart
    f.restart("web-2", "nginx")
    assert f.health() == []


def test_renewed_certificate_is_served_only_after_restart():
    f = fleet("cert-expired")
    f.renew_certificate("web-1")
    assert any("not loaded" in p for p in f.health())
    f.restart("web-1", "nginx")
    assert f.health() == []


def test_oom_worker_restart():
    f = fleet("oom-worker")
    f.restart("app-1", "checkout-worker")
    assert f.health() == []


def test_restarting_the_database_does_not_fix_a_leaking_worker():
    f = fleet("db-connections")
    assert "climbed back" in f.restart("db-1", "postgres")
    assert any("connections" in p for p in f.health())
    f.restart("app-1", "checkout-worker")
    assert f.health() == []


def test_unknown_host_and_service_are_reported():
    f = fleet("disk-full")
    with pytest.raises(ValueError, match="unknown host"):
        f.restart("web-9", "nginx")
    with pytest.raises(ValueError, match="no service"):
        f.render_logs("web-1", "redis")


def test_store_round_trips_through_json(tmp_path):
    path = tmp_path / "fleet.json"
    FleetStore(path, fleet("bad-config"))
    store = FleetStore(path)
    with store.edit() as f:
        f.rollback_config("web-2", "nginx")
    again = FleetStore(path).load()
    assert len(again.hosts["web-2"].services["nginx"].configs) == 1
    assert dumps(again) == dumps(store.load())
