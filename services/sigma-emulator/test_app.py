"""Эмулятор точки приёма. TestClient, без сети и без шлюза."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))

from app import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGMA_EMULATOR_STORE", str(tmp_path / "store.json"))
    return TestClient(app)


def _register(client, active=True):
    response = client.post("/api-gateway/events/sources/", json={
        "name": "mri-diagnosis-events",
        "description": "события о результате",
        "domain": "healthcare",
        "ip": "0.0.0.0/0",
        "active": active,
        "data_schema": {
            "type": "object",
            "properties": {
                "Id": {"type": "string"},
                "modality": {"type": "string"},
                "timestamp": {"type": "string"},
                "source": {"type": "string", "minLength": 1},
                "description": {"type": "string"},
                "payload": {"type": "object"},
            },
            "required": [
                "Id", "modality", "timestamp", "source", "description", "payload",
            ],
        },
    })
    assert response.status_code == 201, response.text
    body = response.json()
    return body["id"] if isinstance(body, dict) else body


def _post_valid(client, source=None):
    if source is None:
        source = _register(client)
    msg = {
        "Id": "a",
        "modality": "Mri",
        "timestamp": "2026-12-01T10:00:00Z",
        "source": "FCN",
        "description": "glioblastoma",
        "payload": {"correlation_id": "c1"},
    }
    return client.post(
        f"/api-gateway/events/sources/{source}/events/",
        json={"msg": msg},
    )


def test_accepted_event_is_stored_unchanged(client):
    """Шаг 3 таблицы 21: принятое видно в неизменном виде."""
    source = _register(client)
    msg = {
        "Id": "a", "modality": "Mri", "timestamp": "2026-12-01T10:00:00Z",
        "source": "FCN", "description": "glioblastoma",
        "payload": {"correlation_id": "c1"},
    }
    assert client.post(
        f"/api-gateway/events/sources/{source}/events/",
        json={"msg": msg},
    ).status_code == 201
    stored = client.get(f"/api-gateway/events/sources/{source}/events/").json()
    assert stored[0]["msg"] == msg


def test_success_body_is_the_string_ok(client):
    assert _post_valid(client).json() == "ok"


def test_missing_trailing_slash_is_401(client):
    """Так ведёт себя шлюз: правило публичного маршрута не совпадает."""
    source = _register(client)
    assert client.post(
        f"/api-gateway/events/sources/{source}/events",
        json={"msg": {}},
    ).status_code == 401


def test_body_without_msg_is_422(client):
    source = _register(client)
    assert client.post(
        f"/api-gateway/events/sources/{source}/events/",
        json={"Id": "a"},
    ).status_code == 422


def test_msg_violating_the_source_schema_is_422(client):
    """Строгое прочтение: описание, отметка времени и payload обязательны."""
    source = _register(client)
    assert client.post(
        f"/api-gateway/events/sources/{source}/events/",
        json={"msg": {"Id": "a"}},
    ).status_code == 422


def test_period_summary_is_not_forced_into_the_event_envelope(client):
    """Свод — другой источник. У него нет description и timestamp."""
    response = client.post("/api-gateway/events/sources/", json={
        "name": "mri-period-stats",
        "description": "свод",
        "domain": "healthcare",
        "ip": "0.0.0.0/0",
        "active": True,
        "data_schema": {
            "type": "object",
            "properties": {
                "period": {"type": "object"},
                "modality": {"type": "string"},
                "studies_total": {"type": "integer"},
                "detected_total": {"type": "integer"},
                "by_class": {"type": "object"},
            },
            "required": [
                "period", "modality", "studies_total", "detected_total", "by_class",
            ],
        },
    })
    source = response.json()["id"]
    msg = {
        "period": {"start": "2026-12-01T00:00:00Z", "end": "2026-12-02T00:00:00Z"},
        "modality": "Mri",
        "studies_total": 3,
        "detected_total": 1,
        "by_class": {"normal": 2, "glioblastoma": 1, "multiple_sclerosis": 0},
    }
    posted = client.post(
        f"/api-gateway/events/sources/{source}/events/", json={"msg": msg},
    )
    assert posted.status_code == 201
    stored = client.get(f"/api-gateway/events/sources/{source}/events/").json()
    assert stored[0]["msg"] == msg


def test_inactive_source_is_403(client):
    source = _register(client, active=False)
    assert _post_valid(client, source).status_code == 403
