"""Ролевая модель: врач-рентгенолог и врач-эксперт.

ПМИ, раздел «Требования к ролям и доступу» и таблица 18: рентгенолог
просматривает результаты и отчёты, эксперт имеет доступ к ручному
редактированию. Проверка на стороне сервера, а не только в интерфейсе:
скрытая кнопка защитой не является.
"""
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).parent))

import roles


@pytest.fixture
def roles_config(tmp_path, monkeypatch):
    """Свой файл ролей вместо рабочего конфига."""
    path = tmp_path / "roles.yaml"
    path.write_text(
        "roles:\n"
        "  e.roppert: expert\n"
        "  doctor@example.com: radiologist\n"
        "default_role: radiologist\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(roles, "ROLES_CONFIG", path)
    return path


def test_the_expert_login_is_an_expert(roles_config):
    assert roles.role_for_login("e.roppert") == roles.EXPERT
    assert roles.is_expert("e.roppert") is True


def test_the_doctor_login_is_a_radiologist(roles_config):
    assert roles.role_for_login("doctor@example.com") == roles.RADIOLOGIST
    assert roles.is_expert("doctor@example.com") is False


def test_an_unknown_login_gets_the_least_privilege(roles_config):
    assert roles.role_for_login("someone.else") == roles.RADIOLOGIST
    assert roles.is_expert("someone.else") is False


def test_a_login_is_matched_ignoring_case_and_spaces(roles_config):
    assert roles.role_for_login("  E.Roppert  ") == roles.EXPERT


def test_no_config_means_nobody_is_an_expert(tmp_path, monkeypatch):
    """Отсутствие файла не должно раздавать права, только отбирать."""
    monkeypatch.setattr(roles, "ROLES_CONFIG", tmp_path / "absent.yaml")

    assert roles.role_for_login("e.roppert") == roles.RADIOLOGIST
    assert roles.is_expert("e.roppert") is False


def test_an_unparseable_config_means_nobody_is_an_expert(tmp_path, monkeypatch):
    path = tmp_path / "broken.yaml"
    path.write_text("roles: [this is not a mapping\n", encoding="utf-8")
    monkeypatch.setattr(roles, "ROLES_CONFIG", path)

    assert roles.is_expert("e.roppert") is False


def test_an_unknown_role_name_is_not_trusted(tmp_path, monkeypatch):
    """Опечатка в конфиге не должна давать прав."""
    path = tmp_path / "typo.yaml"
    path.write_text("roles:\n  e.roppert: expret\n", encoding="utf-8")
    monkeypatch.setattr(roles, "ROLES_CONFIG", path)

    assert roles.role_for_login("e.roppert") == roles.RADIOLOGIST


# --- охрана эндпоинтов ------------------------------------------------------

def test_require_expert_lets_the_expert_through(roles_config, monkeypatch):
    monkeypatch.setattr(roles, "_session_login",
                        lambda session_id: "e.roppert")

    assert roles.require_expert("sess-1") == "e.roppert"


def test_require_expert_refuses_the_radiologist(roles_config, monkeypatch):
    monkeypatch.setattr(roles, "_session_login",
                        lambda session_id: "doctor@example.com")

    with pytest.raises(HTTPException) as exc:
        roles.require_expert("sess-1")
    assert exc.value.status_code == 403
    assert "эксперт" in exc.value.detail.lower()


def test_require_expert_refuses_an_unknown_session(roles_config, monkeypatch):
    """Нет сессии — 401, это другая ошибка, чем «не хватает прав»."""
    monkeypatch.setattr(roles, "_session_login",
                        lambda session_id: roles._NO_SESSION)

    with pytest.raises(HTTPException) as exc:
        roles.require_expert("sess-gone")
    assert exc.value.status_code == 401


def test_a_session_without_a_login_is_403_not_401(roles_config, monkeypatch):
    """Сессия есть, а кто в ней работает — неизвестно. Прав не даём."""
    monkeypatch.setattr(roles, "_session_login", lambda session_id: None)

    with pytest.raises(HTTPException) as exc:
        roles.require_expert("sess-1")
    assert exc.value.status_code == 403


def test_require_expert_refuses_a_missing_session_id(roles_config):
    with pytest.raises(HTTPException) as exc:
        roles.require_expert(None)
    assert exc.value.status_code == 401
