"""Роли пользователей: врач-рентгенолог и врач-эксперт.

ПМИ требует разграничения доступа (раздел «Требования к ролям и доступу»,
таблица 18): рентгенолог просматривает результаты и структурированные
отчёты, эксперт дополнительно получает доступ к завершённым исследованиям
и ручному редактированию масок.

Роль определяется по логину Kappa — у Kappa своего понятия наших ролей нет,
а `userTypeId` описывает её собственную модель пользователей, не нашу.
Соответствие задано явно в `configs/roles.yaml`, вне кода: добавить
эксперта должно быть решением, а не правкой исходников.

Проверка живёт на сервере. Спрятанная в интерфейсе кнопка — не защита:
комиссия вскроет это одним запросом из консоли браузера.
"""
import logging
from pathlib import Path
from typing import Optional

import yaml
from fastapi import HTTPException

logger = logging.getLogger(__name__)

RADIOLOGIST = "radiologist"
EXPERT = "expert"
KNOWN_ROLES = (RADIOLOGIST, EXPERT)

# Наименьшие права. Всё, что не распознано — отсутствующий файл, битый
# YAML, опечатка в названии роли, незнакомый логин — приводит сюда:
# неопределённость должна отбирать права, а не раздавать их.
DEFAULT_ROLE = RADIOLOGIST

ROLES_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "roles.yaml"

ROLE_NAMES_RU = {
    RADIOLOGIST: "врач-рентгенолог",
    EXPERT: "врач-эксперт",
}


def _load_mapping() -> dict:
    """Соответствие логин → роль из конфига.

    Файл читается на каждый вызов: он крошечный, а `configs/` смонтирован
    в контейнер, поэтому правка роли вступает в силу без пересборки и
    перезапуска.
    """
    try:
        raw = yaml.safe_load(ROLES_CONFIG.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.warning("Конфиг ролей не найден (%s), все роли по умолчанию: %s",
                       ROLES_CONFIG, DEFAULT_ROLE)
        return {}
    except (OSError, yaml.YAMLError) as exc:
        logger.error("Конфиг ролей не читается (%s): %s — все роли по умолчанию",
                     ROLES_CONFIG, exc)
        return {}

    mapping = (raw or {}).get("roles")
    if not isinstance(mapping, dict):
        logger.error("В конфиге ролей нет раздела roles — все роли по умолчанию")
        return {}
    return {str(login).strip().lower(): str(role).strip().lower()
            for login, role in mapping.items()}


def role_for_login(login: Optional[str]) -> str:
    """Роль по логину Kappa. Незнакомый логин получает наименьшие права."""
    if not login:
        return DEFAULT_ROLE
    role = _load_mapping().get(str(login).strip().lower())
    if role in KNOWN_ROLES:
        return role
    if role is not None:
        logger.error("Неизвестная роль %r для логина %r — применяется %s",
                     role, login, DEFAULT_ROLE)
    return DEFAULT_ROLE


def is_expert(login: Optional[str]) -> bool:
    return role_for_login(login) == EXPERT


_NO_SESSION = object()


def _session_login(session_id: Optional[str]):
    """Логин владельца сессии Kappa.

    Три разных исхода, и путать их нельзя: `_NO_SESSION` — сессии нет
    вообще, None — сессия есть, но логин в ней неизвестен, строка — логин.
    Второй случай не повод пускать: кто пришёл, мы знаем, а кем он
    работает — нет.
    """
    from kappa_auth import get_session

    if not session_id:
        return _NO_SESSION
    session = get_session(session_id)
    if not session:
        return _NO_SESSION
    return session.get("user_name")


def role_for_session(session_id: Optional[str]) -> Optional[str]:
    """Роль владельца сессии. None — сессии нет, роли тоже."""
    login = _session_login(session_id)
    if login is _NO_SESSION:
        return None
    return role_for_login(login)


def require_expert(session_id: Optional[str]) -> Optional[str]:
    """Пропустить только эксперта. Возвращает его логин.

    401 и 403 — разные ответы на разные вопросы: в первом случае мы не
    знаем, кто пришёл, во втором знаем и отказываем.
    """
    login = _session_login(session_id)
    if login is _NO_SESSION:
        raise HTTPException(status_code=401,
                            detail="Сессия Kappa не найдена или истекла")
    if not is_expert(login):
        raise HTTPException(
            status_code=403,
            detail="Действие доступно только роли «врач-эксперт». "
                   f"Текущая роль: «{ROLE_NAMES_RU[role_for_login(login)]}»",
        )
    return login
