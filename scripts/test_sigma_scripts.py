"""Три скрипта СИГМА. Клиент заменён, сокет не открывается."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "backend"))


class _Client:
    """Регистрация отвечает двумя UUID. Отправка падает, не выходя в сеть."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def register_source(self, name, description, domain, ip, data_schema):
        if name == "mri-diagnosis-events":
            return "11111111-1111-1111-1111-111111111111"
        if name == "mri-period-stats":
            return "22222222-2222-2222-2222-222222222222"
        raise AssertionError(name)

    def list_events(self, source_id, *, processed=False, limit=100):
        return []

    def send_event(self, source_id, msg):
        raise ConnectionError("down")


def _sigma_yaml(tmp_path) -> Path:
    path = tmp_path / "sigma.yaml"
    path.write_text(
        "enabled: true\n"
        "contour: emulator\n"
        "endpoints:\n"
        "  emulator: http://127.0.0.1:9/api-gateway\n"
        "  external: https://fwsigma.nsu.ru/api-gateway\n"
        "keycloak_url: https://fwsigma.nsu.ru/keycloak\n"
        "realm: sigma\n"
        "client_id: sigma-frontend\n"
        "redirect_uri: http://localhost:3000/callback\n"
        "sources:\n"
        "  events: {name: mri-diagnosis-events, domain: healthcare, ip: 0.0.0.0/0}\n"
        "  stats: {name: mri-period-stats, domain: healthcare, ip: 0.0.0.0/0}\n",
        encoding="utf-8",
    )
    return path


def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGMA_CONFIG_PATH", str(_sigma_yaml(tmp_path)))
    monkeypatch.setenv("SIGMA_OUTBOX_PATH", str(tmp_path / "outbox.json"))
    monkeypatch.setenv("SIGMA_SOURCES_PATH", str(tmp_path / "sigma_sources.json"))
    monkeypatch.setenv("SIGMA_STATS_TRACE_PATH", str(tmp_path / "sigma_delivery_stats.json"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'stats.db'}")
    monkeypatch.setenv("SIGMA_USER_EMAIL", "a@b.c")
    monkeypatch.setenv("SIGMA_USER_PASSWORD", "secret")
    monkeypatch.setattr("sigma_client.SigmaClient", _Client)


def _outbox(tmp_path):
    return tmp_path / "outbox.json"


def _run_register(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    import sigma_register_sources
    assert sigma_register_sources.main([]) == 0


def _run_send_stats(tmp_path, monkeypatch, start="2026-12-01", end="2026-12-02",
                    registered=True):
    _isolate(tmp_path, monkeypatch)
    if registered:
        (tmp_path / "sigma_sources.json").write_text(json.dumps({
            "events": "11111111-1111-1111-1111-111111111111",
            "stats": "22222222-2222-2222-2222-222222222222",
        }), encoding="utf-8")
    import sigma_send_period_stats
    return sigma_send_period_stats.main(["--start", start, "--end", end])


def test_register_writes_both_source_ids(tmp_path, monkeypatch):
    _run_register(tmp_path, monkeypatch)
    saved = json.loads((tmp_path / "sigma_sources.json").read_text())
    assert set(saved) == {"events", "stats"}


def test_register_keeps_min_length_on_the_organization(tmp_path, monkeypatch):
    """Пустая организация должна отсекаться схемой источника, не только нашей проверкой."""
    seen = {}
    original = _Client.register_source

    def spy(self, name, description, domain, ip, data_schema):
        seen[name] = data_schema
        return original(self, name, description, domain, ip, data_schema)

    monkeypatch.setattr(_Client, "register_source", spy)
    _run_register(tmp_path, monkeypatch)
    assert seen["mri-diagnosis-events"]["properties"]["source"]["minLength"] == 1


def test_send_stats_queues_one_document_with_period_correlation(tmp_path, monkeypatch):
    _run_send_stats(tmp_path, monkeypatch, start="2026-12-01", end="2026-12-02")
    item = json.loads(_outbox(tmp_path).read_text())[0]
    assert item["correlation_id"] == "2026-12-01T00:00:00Z:2026-12-02T00:00:00Z"
    assert item["source"] == "stats"


def test_stats_delivery_trace_is_outside_any_run(tmp_path, monkeypatch):
    """Свод покрывает много прогонов, поэтому его след общий."""
    _run_send_stats(tmp_path, monkeypatch, start="2026-12-01", end="2026-12-02")
    trace = json.loads((tmp_path / "sigma_delivery_stats.json").read_text())
    assert trace["attempts"][0]["correlation_id"].startswith("2026-12-01")
    assert trace["contour"] == "emulator"


def test_two_periods_leave_two_entries(tmp_path, monkeypatch):
    """Шаг 4 таблицы 22: тренд виден по двум записям."""
    _run_send_stats(tmp_path, monkeypatch, start="2026-12-01", end="2026-12-02")
    _run_send_stats(tmp_path, monkeypatch, start="2026-12-02", end="2026-12-03")
    trace = json.loads((tmp_path / "sigma_delivery_stats.json").read_text())
    assert len(trace["attempts"]) == 2


def test_send_refuses_when_sources_are_not_registered(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as excinfo:
        _run_send_stats(tmp_path, monkeypatch, registered=False)
    assert "sigma_register_sources" in str(excinfo.value)


def test_flush_script_refuses_without_sources(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    import sigma_flush_outbox
    with pytest.raises(SystemExit) as excinfo:
        sigma_flush_outbox.main([])
    assert "sigma_register_sources" in str(excinfo.value)
