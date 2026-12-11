"""Чтение configs/sigma.yaml: контур выбирает адрес, выключатель читается как есть.

Неизвестный контур отказывается сразу. Молчаливый запасной адрес отправил бы
события не туда, и по журналу этого было бы не видно.
"""
from dataclasses import dataclass
from pathlib import Path

import os

import yaml

KNOWN_CONTOURS = ("emulator", "external")


@dataclass(frozen=True)
class SourceSpec:
    """Один регистрируемый источник: имя на платформе, домен, подсеть."""

    name: str
    domain: str
    ip: str


@dataclass(frozen=True)
class SigmaConfig:
    """Разобранный конфиг. `endpoint` уже выбран по `contour` и без слеша."""

    enabled: bool
    contour: str
    endpoint: str
    keycloak_url: str
    realm: str
    client_id: str
    redirect_uri: str
    sources: dict


def load_sigma_config(path=None) -> SigmaConfig:
    """Прочитать конфиг. `path=None` — `configs/sigma.yaml` репозитория."""
    if path is None:
        path = os.environ.get("SIGMA_CONFIG_PATH") or (
            Path(__file__).resolve().parent.parent / "configs" / "sigma.yaml"
        )
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Конфиг СИГМА не найден: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    contour = data.get("contour")
    if contour not in KNOWN_CONTOURS:
        known = ", ".join(KNOWN_CONTOURS)
        raise ValueError(
            f"Неизвестный контур СИГМА {contour!r}; известны: {known}"
        )

    endpoints = data.get("endpoints") or {}
    endpoint = str(endpoints.get(contour) or "").rstrip("/")
    sources = {
        key: SourceSpec(name=spec["name"], domain=spec["domain"], ip=spec["ip"])
        for key, spec in (data.get("sources") or {}).items()
    }
    return SigmaConfig(
        enabled=bool(data.get("enabled")),
        contour=contour,
        endpoint=endpoint,
        keycloak_url=str(data.get("keycloak_url") or "").rstrip("/"),
        realm=str(data.get("realm") or "sigma"),
        client_id=str(data.get("client_id") or ""),
        redirect_uri=str(data.get("redirect_uri") or ""),
        sources=sources,
    )
