#!/usr/bin/env python3
"""Положить свод за период в очередь и попытаться его вывезти.

Свод не привязан к прогону, поэтому след пишется в
backend/data/sigma_delivery_stats.json, а не в каталог какого-то запуска.
Две записи за два периода и есть тренд, который смотрит комиссия.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

NOT_REGISTERED = (
    "источник не зарегистрирован, выполните scripts/sigma_register_sources.py"
)


def main(argv=None) -> int:
    from sigma_client import client_from_config
    from sigma_config import load_sigma_config
    from sigma_outbox import enqueue, flush, outbox_path, sources_path, stats_trace_path
    from sigma_period_stats import build_period_stats, parse_period

    parser = argparse.ArgumentParser(description="Отправить свод СИГМА за период")
    parser.add_argument("--start", required=True, help="Начало периода, ISO 8601")
    parser.add_argument("--end", required=True, help="Конец периода, не включая его")
    args = parser.parse_args(argv)

    source_ids = _source_ids(sources_path())
    if "stats" not in source_ids:
        raise SystemExit(NOT_REGISTERED)

    config = load_sigma_config()
    start, end = parse_period(args.start, args.end)
    db = _open_db()
    try:
        documents = build_period_stats(db, start, end)
    finally:
        db.close()

    if not documents:
        print("За период событий нет, отправлять нечего")
        return 0

    # Документ на каждую модальность: `modality` в своде — одно скалярное
    # поле, и МРТ с рентгеном в одном документе не уживаются. Модальность
    # входит в correlation_id, иначе два документа за один период
    # неразличимы.
    items = []
    for document in documents:
        period = document["period"]
        items.append({
            "kind": "stats",
            "source": "stats",
            "msg": document,
            "correlation_id":
                f"{period['start']}:{period['end']}:{document['modality']}",
        })
    correlation = ", ".join(item["correlation_id"] for item in items)
    enqueue(items, outbox_path())

    result = flush(
        outbox_path(), client_from_config(config), source_ids, contour=config.contour,
    )
    _append_trace(stats_trace_path(), config, correlation, result)
    print(
        f"contour={config.contour} correlation={correlation} "
        f"sent={result.sent} failed={result.failed}"
    )
    return 0


def _source_ids(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _open_db():
    """Своя сессия: DATABASE_URL теста не должен упираться в уже созданный движок."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from config import settings
    from database import Base

    url = os.environ.get("DATABASE_URL") or settings.database_url
    connect = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def _append_trace(path: Path, config, correlation: str, result) -> None:
    if path.is_file():
        trace = json.loads(path.read_text(encoding="utf-8"))
    else:
        trace = {"contour": config.contour, "endpoint": config.endpoint, "attempts": []}
    trace["contour"] = config.contour
    trace["endpoint"] = config.endpoint
    attempt = {"correlation_id": correlation}
    for item in getattr(result, "attempts", []) or []:
        if item.get("correlation_id") == correlation:
            attempt.update(item)
            break
    trace.setdefault("attempts", []).append(attempt)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(trace, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    sys.exit(main())
