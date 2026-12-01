"""Конфигурация отправки в СИГМУ: контур, адреса, выключатель."""
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from sigma_config import load_sigma_config


def _write(tmp_path, *, enabled=True, contour="emulator",
           emulator_url="http://sigma-emulator:5003/api-gateway",
           external_url="https://fwsigma.nsu.ru/api-gateway"):
    path = tmp_path / "sigma.yaml"
    path.write_text(yaml.safe_dump({
        "enabled": enabled,
        "contour": contour,
        "endpoints": {"emulator": emulator_url, "external": external_url},
        "keycloak_url": "https://fwsigma.nsu.ru/keycloak",
        "realm": "sigma",
        "client_id": "sigma-frontend",
        "redirect_uri": "http://localhost:3000/callback",
        "sources": {
            "events": {"name": "mri-diagnosis-events", "domain": "healthcare",
                       "ip": "0.0.0.0/0"},
            "stats": {"name": "mri-period-stats", "domain": "healthcare",
                      "ip": "0.0.0.0/0"},
        },
    }, allow_unicode=True), encoding="utf-8")
    return path


def test_endpoint_follows_the_contour(tmp_path):
    config = load_sigma_config(_write(tmp_path, contour="emulator"))
    assert config.contour == "emulator"
    assert config.endpoint == "http://sigma-emulator:5003/api-gateway"


def test_external_contour_selects_the_other_address(tmp_path):
    config = load_sigma_config(_write(tmp_path, contour="external"))
    assert config.endpoint == "https://fwsigma.nsu.ru/api-gateway"


def test_disabled_config_loads_and_says_so(tmp_path):
    """Выключатель должен читаться, а не ронять загрузку."""
    assert load_sigma_config(_write(tmp_path, enabled=False)).enabled is False


def test_unknown_contour_is_refused(tmp_path):
    """Опечатка в контуре не должна молча уехать на внешний адрес."""
    with pytest.raises(ValueError) as excinfo:
        load_sigma_config(_write(tmp_path, contour="prod"))
    assert "emulator" in str(excinfo.value) and "external" in str(excinfo.value)


def test_endpoint_never_keeps_a_trailing_slash(tmp_path):
    """Инструкция: базовый URL задаётся без завершающего слеша."""
    config = load_sigma_config(
        _write(tmp_path, emulator_url="http://sigma-emulator:5003/api-gateway/"))
    assert config.endpoint == "http://sigma-emulator:5003/api-gateway"


def test_sources_carry_name_domain_and_subnet(tmp_path):
    config = load_sigma_config(_write(tmp_path))
    assert set(config.sources) == {"events", "stats"}
    assert config.sources["events"].name == "mri-diagnosis-events"
    assert config.sources["stats"].ip == "0.0.0.0/0"


def test_a_missing_file_is_refused_by_path(tmp_path):
    """Текст ошибки должен называть путь: конфиг расходится по машинам."""
    with pytest.raises(FileNotFoundError) as excinfo:
        load_sigma_config(tmp_path / "nope.yaml")
    assert "nope.yaml" in str(excinfo.value)
