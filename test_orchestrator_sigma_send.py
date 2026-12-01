"""Отправка в конце прогона не имеет права уронить уже состоявшуюся обработку."""
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

import sigma_outbox
from orchestrator import _write_sigma_events

NOW = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
LOG = logging.getLogger("test-sigma-send")


def _raises(exc_type):
    def boom(*args, **kwargs):
        raise exc_type("down")
    return boom


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Очередь и кэш источников — только tmp. Иначе тест пишет в backend/data."""
    monkeypatch.setenv("SIGMA_ID_SALT", "test-salt")
    monkeypatch.setenv("SIGMA_OUTBOX_PATH", str(tmp_path / "outbox.json"))
    monkeypatch.setenv("SIGMA_SOURCES_PATH", str(tmp_path / "missing-sources.json"))


def _config(tmp_path, enabled=True):
    out = tmp_path / "run"
    report = (
        out / "segmentation" / "sub-001" / "ses-001" / "anat" / "glioblastoma"
        / "sub-001_ses-001_t1_volume_report.json"
    )
    report.parent.mkdir(parents=True)
    report.write_text(
        json.dumps({"total_tumor": {"voxel_count": 4}}), encoding="utf-8",
    )
    mapping = out / "bids_organized" / "dataset_mapping.json"
    mapping.parent.mkdir(parents=True)
    mapping.write_text(json.dumps({
        "patients": {"sub-001": {"original_id": "X116441"}},
    }), encoding="utf-8")
    sigma = tmp_path / "sigma.yaml"
    flag = "true" if enabled else "false"
    sigma.write_text(
        f"enabled: {flag}\n"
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
    return {
        "general": {
            "root_output_dir": str(out),
            "lesion_type": "glioblastoma",
            "kappa_user_name": "e.roppert",
            "sigma_config": str(sigma),
        }
    }


def _ok_stats():
    return {"stage_06_segmentation": {"status": "SUCCESS", "time": 1}}


def _outbox(tmp_path):
    return tmp_path / "outbox.json"


def test_unreachable_platform_does_not_fail_the_run(tmp_path, monkeypatch):
    """Обработка состоялась; аналитика не вправе её испортить."""
    monkeypatch.setattr(sigma_outbox, "flush", _raises(ConnectionError))
    _write_sigma_events(_config(tmp_path), ROOT, _ok_stats(), NOW, False, LOG)


def test_events_stay_queued_when_sending_fails(tmp_path, monkeypatch):
    _write_sigma_events(_config(tmp_path), ROOT, _ok_stats(), NOW, False, LOG)
    assert len(json.loads(_outbox(tmp_path).read_text())) == 1


def test_disabled_config_queues_nothing(tmp_path):
    _write_sigma_events(
        _config(tmp_path, enabled=False), ROOT, _ok_stats(), NOW, False, LOG,
    )
    assert not _outbox(tmp_path).exists()


def test_contour_is_named_in_the_log(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    _write_sigma_events(_config(tmp_path), ROOT, _ok_stats(), NOW, False, LOG)
    assert "emulator" in caplog.text


def test_delivery_trace_names_the_contour_and_the_address(tmp_path):
    _write_sigma_events(_config(tmp_path), ROOT, _ok_stats(), NOW, False, LOG)
    trace = json.loads((tmp_path / "run" / "logs" / "sigma_delivery.json").read_text())
    assert trace["contour"] == "emulator"
    assert trace["endpoint"].endswith("/api-gateway")
