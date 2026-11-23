"""Экспертные эндпоинты закрыты от роли «врач-рентгенолог».

Проверяется именно сервер: интерфейс кнопки прячет, но защитой это не
является. Роли берутся из рабочего configs/roles.yaml — тест заодно
подтверждает, что он описывает то, что мы думаем.
"""
import io
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient

import roles
from app import app

client = TestClient(app)

EXPERT_LOGIN = "e.roppert"
DOCTOR_LOGIN = "bairt.nsu@gmail.com"


@pytest.fixture
def as_radiologist(monkeypatch):
    monkeypatch.setattr(roles, "_session_login", lambda session_id: DOCTOR_LOGIN)


@pytest.fixture
def as_expert(monkeypatch):
    monkeypatch.setattr(roles, "_session_login", lambda session_id: EXPERT_LOGIN)


def test_the_working_config_says_what_we_think():
    assert roles.role_for_login(EXPERT_LOGIN) == roles.EXPERT
    assert roles.role_for_login(DOCTOR_LOGIN) == roles.RADIOLOGIST


# --- каждый мутирующий эндпоинт ---------------------------------------------

def _call_validation_action():
    return client.post("/api/validation/action", json={
        "entity_id": "e-1", "dataset_id": 375, "session_id": "sess-1",
        "action": "confirm",
    })


def _call_slicer_open():
    return client.post("/api/slicer/open/run-1?session_id=sess-1")


def _call_slicer_open_from_kappa():
    return client.post(
        "/api/slicer/open-from-kappa/e-1?dataset_id=375&session_id=sess-1")


def _call_sync_masks():
    return client.post("/api/validation/sync-masks/e-1?session_id=sess-1")


def _call_upload_mask():
    return client.post(
        "/api/validation/upload-mask",
        data={"entity_id": "e-1", "dataset_id": "375",
              "session_id": "sess-1", "run_id": ""},
        files={"file": ("mask.nii.gz", io.BytesIO(b"not-really"),
                        "application/gzip")},
    )


ENDPOINTS = [
    ("validation/action", _call_validation_action),
    ("slicer/open", _call_slicer_open),
    ("slicer/open-from-kappa", _call_slicer_open_from_kappa),
    ("validation/sync-masks", _call_sync_masks),
    ("validation/upload-mask", _call_upload_mask),
]


@pytest.mark.parametrize("name,call", ENDPOINTS, ids=[n for n, _ in ENDPOINTS])
def test_a_radiologist_is_refused(name, call, as_radiologist):
    response = call()

    assert response.status_code == 403, f"{name} пропустил рентгенолога"
    assert "эксперт" in response.json()["detail"].lower()


@pytest.mark.parametrize("name,call", ENDPOINTS, ids=[n for n, _ in ENDPOINTS])
def test_an_expert_is_not_refused_by_the_role_check(name, call, as_expert):
    """Дальше вызов может упасть по другим причинам — но не по роли."""
    response = call()

    assert response.status_code != 403, f"{name} отказал эксперту"


def test_an_unknown_session_is_401_not_403(monkeypatch):
    monkeypatch.setattr(roles, "_session_login",
                        lambda session_id: roles._NO_SESSION)

    response = _call_validation_action()

    assert response.status_code == 401


# --- роль видна клиенту -----------------------------------------------------

def test_kappa_me_reports_the_role():
    session = {
        "user_name": EXPERT_LOGIN, "first_name": "Kate", "last_name": "R",
        "token_expiry": "2026-12-01T00:00:00",
    }
    with patch("app.get_session", return_value=session):
        response = client.get("/api/kappa/me?session_id=sess-1")

    assert response.status_code == 200
    body = response.json()
    assert body["role"] == roles.EXPERT
    assert body["role_ru"] == "врач-эксперт"


def test_kappa_me_reports_the_radiologist_role():
    session = {
        "user_name": DOCTOR_LOGIN, "first_name": "Doc", "last_name": "T",
        "token_expiry": "2026-12-01T00:00:00",
    }
    with patch("app.get_session", return_value=session):
        response = client.get("/api/kappa/me?session_id=sess-1")

    assert response.json()["role"] == roles.RADIOLOGIST
