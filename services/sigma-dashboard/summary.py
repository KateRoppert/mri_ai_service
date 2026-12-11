"""Сводка по обработанным исследованиям для платформы СИГМА.

Отдельно от основного сервиса намеренно. Панель смотрит наружу, а в сервисе
нет аутентификации: вход в Kappa необязателен, а выдача снимков, отчётов и
запуск обработки открыты без сессии. Если бы сводка жила внутри сервиса, её
от снимков отделяла бы только настройка маршрутов. Здесь же кода, умеющего
отдать изображение, физически нет — защита по построению.

Откуда берутся числа. Классы и организации читаются из таблицы
`sigma_events`, то есть из журнала того, что уехало в СИГМУ. Считать их
заново по отчётам сегментации было бы точнее технически и хуже по существу:
расхождение между нашей панелью и платформой объяснить нельзя, а совпадение
не требует объяснений. Читать те же события из файлов прогона panel не может
по другой причине — файлы лежат среди клинических данных, и ради четырёх
полей пришлось бы смонтировать сюда разделы со снимками.

Время обработки и исходы прогонов берутся из `pipeline_runs` — в событиях их
нет, и они описывают работу сервиса, а не пациентов.

Решения («направить к фтизиатру», «внеплановый скрининг») панель НЕ
показывает: пороги настраиваются на стороне СИГМЫ, модуль формирует события и
статистику. Рисовать у себя чужое решение значит подменять их функцию.
"""
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath
from typing import Dict, List, Optional

from sigma_aggregate import class_of, totals

#: Порог ПМИ на обработку одного исследования.
PROCESSING_LIMIT_SECONDS = 300

#: Человеческие названия классов. Ключи — значения поля `description`
#: события, то есть то, что реально уехало в СИГМУ.
CLASS_NAMES = {
    "normal": "Норма",
    "glioblastoma": "Подозрение: глиобластома",
    "multiple_sclerosis": "Подозрение: рассеянный склероз",
    "tuberculosis": "Подозрение: туберкулёз",
}


def _parse(value) -> Optional[datetime]:
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _utc_text(moment: datetime) -> str:
    """Та же форма, в которой время лежит в `occurred_utc`."""
    return moment.astimezone(timezone.utc).replace(tzinfo=None).isoformat()


def _read(connection: sqlite3.Connection, since: datetime):
    """События и прогоны за период. Нет таблицы событий — значит их не было."""
    try:
        events = connection.execute(
            "SELECT run_id, occurred_utc, modality, source, description "
            "FROM sigma_events "
            "WHERE occurred_utc >= ?", (_utc_text(since),)
        ).fetchall()
    except sqlite3.OperationalError:
        events = []
    # Словари, а не sqlite3.Row: общий модуль подсчёта обращается к полям
    # через .get(), которого у Row нет, и работает он не только над SQLite.
    events = [dict(row) for row in events]
    runs = connection.execute(
        "SELECT run_id, status, output_path, started_at, completed_at, created_at "
        "FROM pipeline_runs"
    ).fetchall()
    return events, runs


def build_summary(db_path, *, now: Optional[datetime] = None,
                  days: int = 30, weeks: int = 4) -> dict:
    """Сводка за последние `days` суток.

    Период фиксированный, без выбора: ссылка встраивается в интерфейс СИГМЫ,
    и орган управления смотрит на неё как на табло, а не как на отчётную
    форму с настройками.
    """
    now = now or datetime.now(timezone.utc)
    since = now - timedelta(days=days)

    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        events, runs = _read(connection, since)
    finally:
        connection.close()

    # Числа считает общий с бэкендом модуль: панель и документ, уходящий в
    # СИГМУ, обязаны показывать одно и то же. Здесь модальности складываются
    # — панель показывает работу сервиса целиком; в документ свода такая
    # сумма не идёт.
    fresh = [row for row in events
             if (_parse(row["occurred_utc"]) or since) >= since]
    counted = totals(fresh)

    per_week: List[Counter] = [Counter() for _ in range(weeks)]
    events_per_run: Counter = Counter()
    for row in fresh:
        moment = _parse(row["occurred_utc"])
        if moment is None:
            continue
        per_week[min(int((now - moment).days // 7), weeks - 1)][
            class_of(row["description"])] += 1
        events_per_run[row["run_id"]] += 1

    # Событие помнит прогон по имени каталога выдачи (так его записывает
    # write_run_events), а pipeline_runs.run_id — это UUID. Связывать их
    # напрямую нельзя: совпадений не будет никогда, и время обработки молча
    # осталось бы пустым. Ключ связи — каталог.
    latest_run_in: Dict[str, sqlite3.Row] = {}
    finished = failed = 0
    for run in runs:
        completed = _parse(run["completed_at"])
        moment = completed or _parse(run["created_at"])
        if moment is None or moment < since:
            continue
        if run["status"] == "completed":
            finished += 1
        elif run["status"] == "failed":
            failed += 1

        folder = PurePosixPath(run["output_path"] or "").name
        if not folder or not completed or not _parse(run["started_at"]):
            continue
        # Один каталог могут делить несколько прогонов (повторная обработка,
        # skip_existing + requeue). События в нём от последнего — его время и
        # берём, иначе одно исследование вошло бы в метрику несколько раз.
        previous = latest_run_in.get(folder)
        if previous is None or run["completed_at"] > previous["completed_at"]:
            latest_run_in[folder] = run

    durations: List[float] = []
    for folder, run in latest_run_in.items():
        studies = events_per_run.get(folder, 0)
        if not studies:
            continue
        span = (_parse(run["completed_at"]) - _parse(run["started_at"])).total_seconds()
        # На исследование, а не на прогон: порог ПМИ про исследование.
        durations.append(span / studies)

    durations.sort()
    median = durations[len(durations) // 2] if durations else None

    return {
        "period": {
            "start": since.isoformat().replace("+00:00", "Z"),
            "end": now.isoformat().replace("+00:00", "Z"),
            "days": days,
        },
        "studies_total": counted["studies_total"],
        "detected_total": counted["detected_total"],
        "normal_share": counted["normal_share"],
        "by_class": counted["by_class"],
        "by_organization": counted["by_organization"],
        # Старые недели первыми: так тренд читается слева направо.
        "trend": [dict(week) for week in reversed(per_week)],
        "processing": {
            "median_seconds": round(median) if median is not None else None,
            "max_seconds": round(durations[-1]) if durations else None,
            "limit_seconds": PROCESSING_LIMIT_SECONDS,
            "within_limit": (median is not None
                             and durations[-1] <= PROCESSING_LIMIT_SECONDS),
            "measured_on": len(durations),
        },
        "runs": {"completed": finished, "failed": failed},
    }
