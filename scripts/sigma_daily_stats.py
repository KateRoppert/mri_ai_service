#!/usr/bin/env python3
"""Суточная отправка сводов в СИГМУ. Запускается по расписанию (cron).

Уходят два набора документов:

1. **За прошедшие сутки.** Из суточных документов платформа собирает любой
   период сама, поэтому динамику мы ей не навязываем.
2. **За скользящие 30 дней.** Повторяет сводную панель один в один, чтобы
   не заставлять платформу суммировать тридцать документов.

Каждый набор — по документу на модальность: МРТ и рентген в одном своде не
уживаются, `modality` там одно скалярное поле.

**Повтор за те же сутки не отправляется.** У СИГМЫ нет идемпотентности, и
второй запуск cron в тот же день удвоил бы отчётность. Отправленные периоды
отмечаются в следе отправки. Скользящий тридцатидневный документ меняет
границы каждые сутки и под это правило попадает естественным образом.

Сутки без единого исследования не отправляются: «ноль исследований» и
«сервис не работал» платформа не различит, а утверждать первое мы не вправе.

    python scripts/sigma_daily_stats.py              # за вчера + 30 дней
    python scripts/sigma_daily_stats.py --dry-run    # показать, не отправляя
    python scripts/sigma_daily_stats.py --date 2026-12-07

Расписание на баргузине (crontab хоста, 00:30 по местному времени — после
полуночи, чтобы сутки уже закрылись):

    30 0 * * * cd /home/<...>/mri_ai_service && \\
      docker compose exec -T web python scripts/sigma_daily_stats.py \\
      >> /var/log/sigma_daily_stats.log 2>&1

Запускать надо именно с баргузина: шлюз СИГМЫ сверяет IP отправителя с
подсетью, указанной при регистрации источника, и с другой машины те же
запросы получат 403.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

#: Сутки считаются по местному времени (UTC+7), а не по UTC: отчётность
#: читают люди, для которых день кончается в полночь по Новосибирску.
LOCAL = timezone(timedelta(hours=7))

ROLLING_DAYS = 30

NOT_REGISTERED = (
    "источник не зарегистрирован, выполните scripts/sigma_register_sources.py"
)


def local_day_bounds(day) -> tuple:
    """Границы местных суток в UTC. Период полуоткрытый."""
    start = datetime(day.year, day.month, day.day, tzinfo=LOCAL)
    return start.astimezone(timezone.utc), (start + timedelta(days=1)).astimezone(
        timezone.utc)


def already_sent(trace_path: Path) -> set:
    """Периоды, за которые свод уже уходил, из следа отправки.

    Формат следа общий с `sigma_send_period_stats.py`: это один и тот же
    файл, и расходиться им нельзя — разошедшись однажды, они уронили
    соседний скрипт на чтении чужой формы.
    """
    if not trace_path.is_file():
        return set()
    try:
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    if not isinstance(trace, dict):
        return set()
    sent = set()
    for attempt in trace.get("attempts") or []:
        if not isinstance(attempt, dict) or not attempt.get("correlation_id"):
            continue
        # В одной записи может лежать несколько идентификаторов, склеенных
        # запятой: за запуск уходит по документу на модальность. Сверять
        # надо каждый, иначе защита от повтора молча не сработает.
        for part in str(attempt["correlation_id"]).split(","):
            part = part.strip()
            if part:
                sent.add(part)
    return sent


def main(argv=None) -> int:
    from sigma_client import client_from_config
    from sigma_config import load_sigma_config
    from sigma_outbox import enqueue, flush, outbox_path, sources_path, stats_trace_path
    from sigma_period_stats import build_period_stats

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", help="сутки в формате ГГГГ-ММ-ДД (по умолчанию вчера)")
    parser.add_argument("--dry-run", action="store_true",
                        help="показать документы, ничего не отправляя")
    args = parser.parse_args(argv)

    config = load_sigma_config()
    if not config.enabled:
        print("Отправка в СИГМУ выключена в configs/sigma.yaml")
        return 0

    now = datetime.now(timezone.utc)
    if args.date:
        day = datetime.strptime(args.date, "%Y-%m-%d").date()
    else:
        day = (now.astimezone(LOCAL) - timedelta(days=1)).date()

    day_start, day_end = local_day_bounds(day)
    # Скользящее окно упирается в ту же границу суток, что и суточный
    # документ, а не в «сейчас». Иначе его границы меняются каждую секунду,
    # идентификатор периода всегда новый, и защита от повтора не сработает:
    # два запуска cron в один день дали бы два почти одинаковых документа.
    periods = [
        ("сутки", day_start, day_end),
        ("30 дней", day_end - timedelta(days=ROLLING_DAYS), day_end),
    ]

    db = _open_db()
    try:
        items = []
        for label, start, end in periods:
            documents = build_period_stats(db, start, end)
            if not documents:
                print(f"{label} {start.date()}..{end.date()}: событий нет, пропуск")
                continue
            for document in documents:
                items.append((label, document, _correlation(document)))
    finally:
        db.close()

    if not items:
        print("Отправлять нечего")
        return 0

    sent_before = already_sent(stats_trace_path())
    fresh = []
    for label, document, correlation in items:
        if correlation in sent_before:
            # У СИГМЫ нет идемпотентности: повтор удвоил бы отчётность.
            print(f"{label}: уже отправлено ({correlation}), пропуск")
            continue
        fresh.append((label, document, correlation))

    for label, document, correlation in fresh:
        print(f"{label}: {document['modality']}, исследований "
              f"{document['studies_total']}, выявлено {document['detected_total']}")
        if args.dry_run:
            print(json.dumps(document, ensure_ascii=False, indent=2))

    if args.dry_run:
        print("\nСухой прогон, ничего не отправлено.")
        return 0
    if not fresh:
        return 0

    source_ids = _source_ids(sources_path())
    if "stats" not in source_ids:
        raise SystemExit(NOT_REGISTERED)

    enqueue([{"kind": "stats", "source": "stats", "msg": document,
              "correlation_id": correlation}
             for _, document, correlation in fresh], outbox_path())
    result = flush(outbox_path(), client_from_config(config), source_ids,
                   contour=config.contour)
    correlation = ", ".join(item[2] for item in fresh)
    _append_trace(stats_trace_path(), config, correlation, result)
    print(f"contour={config.contour} sent={result.sent} failed={result.failed}")
    return 0 if result.failed == 0 else 1


def _correlation(document: dict) -> str:
    """Период плюс модальность: без неё два документа неразличимы."""
    period = document["period"]
    return f"{period['start']}:{period['end']}:{document['modality']}"


def _source_ids(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _open_db():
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
    """Дописать попытку. Форма следа — как в sigma_send_period_stats."""
    trace = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            trace = loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            trace = {}
    trace["contour"] = config.contour
    trace["endpoint"] = config.endpoint
    attempt = {
        "correlation_id": correlation,
        "at": datetime.now(timezone.utc).isoformat(),
        "sent": result.sent,
        "failed": result.failed,
    }
    trace.setdefault("attempts", []).append(attempt)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
