#!/usr/bin/env python3
"""Зарегистрировать два источника СИГМА и запомнить их UUID.

Только командная строка: бэкенд источник не регистрирует. UUID пишется в
backend/data/sigma_sources.json, не в configs/sigma.yaml — тот файл в гите,
а идентификатор внешнего контура туда класть нельзя.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

EVENT_SCHEMA = {
    "type": "object",
    "properties": {
        "Id": {"type": "string", "minLength": 1},
        "modality": {"type": "string"},
        "timestamp": {"type": "string"},
        "source": {"type": "string", "minLength": 1},
        "description": {"type": "string"},
        "payload": {
            "type": "object",
            "properties": {"correlation_id": {"type": "string"}},
            "required": ["correlation_id"],
        },
    },
    "required": ["Id", "modality", "timestamp", "source", "description", "payload"],
}

STATS_SCHEMA = {
    "type": "object",
    "properties": {
        "period": {
            "type": "object",
            "properties": {
                "start": {"type": "string"},
                "end": {"type": "string"},
            },
            "required": ["start", "end"],
        },
        # Базовая схема шлюза требует description и timestamp у любого
        # сообщения, не только у события. Объявляем их и у себя.
        "description": {"type": "string", "minLength": 1},
        "timestamp": {"type": "string", "minLength": 1},
        "modality": {"type": "string"},
        "studies_total": {"type": "integer"},
        "detected_total": {"type": "integer"},
        # Набор классов зависит от модальности: в документе про рентген нет
        # глиобластомы, в документе про МРТ нет туберкулёза. Поэтому
        # обязательна только норма — она бывает в любой модальности.
        "by_class": {
            "type": "object",
            "properties": {
                "normal": {"type": "integer"},
                "glioblastoma": {"type": "integer"},
                "multiple_sclerosis": {"type": "integer"},
                "tuberculosis": {"type": "integer"},
            },
            "required": ["normal"],
        },
        # Разбивка по медорганизациям. Новых сведений не раскрывает:
        # организация и так едет в поле source каждого события.
        "by_organization": {"type": "object"},
        "processing": {
            "type": "object",
            "properties": {
                "median_seconds": {"type": "integer"},
                "max_seconds": {"type": "integer"},
                "limit_seconds": {"type": "integer"},
            },
            "required": ["median_seconds", "max_seconds"],
        },
        "payload": {
            "type": "object",
            "properties": {"correlation_id": {"type": "string"}},
            "required": ["correlation_id"],
        },
    },
    "required": ["period", "modality", "studies_total", "detected_total",
                 "by_class", "description", "timestamp"],
}

SCHEMAS = {"events": EVENT_SCHEMA, "stats": STATS_SCHEMA}
DESCRIPTIONS = {
    "events": "Результат одного МРТ-исследования",
    "stats": "Свод МРТ-исследований за период",
}


def main(argv=None) -> int:
    from sigma_client import client_from_config
    from sigma_config import load_sigma_config
    from sigma_outbox import sources_path

    config = load_sigma_config()
    client = client_from_config(config)
    saved = {}
    for key, spec in config.sources.items():
        saved[key] = client.register_source(
            spec.name,
            DESCRIPTIONS.get(key, spec.name),
            spec.domain,
            spec.ip,
            SCHEMAS[key],
        )
        print(f"{key}: {saved[key]}")
    path = sources_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(saved, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
