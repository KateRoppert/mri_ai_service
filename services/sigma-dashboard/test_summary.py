"""Тесты сводки для панели СИГМЫ."""
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from summary import build_summary

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)

SCHEMA = """
CREATE TABLE pipeline_runs (
    run_id TEXT PRIMARY KEY,
    status TEXT,
    output_path TEXT,
    started_at TEXT,
    completed_at TEXT,
    created_at TEXT
);
CREATE TABLE sigma_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    modality TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    occurred_utc TEXT NOT NULL,
    source TEXT,
    description TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
"""


@pytest.fixture
def make_db(tmp_path):
    """Собирает базу из прогонов и их событий; возвращает путь к файлу."""
    db_path = tmp_path / "test.db"

    def _make(runs, *, with_event_table=True):
        connection = sqlite3.connect(db_path)
        connection.executescript(SCHEMA)
        if not with_event_table:
            connection.execute("DROP TABLE sigma_events")
        for index, run in enumerate(runs):
            run_id = f"run{index}"
            # Событие помнит прогон по имени каталога выдачи, а не по UUID.
            folder = run.get("folder", run_id)
            connection.execute(
                "INSERT INTO pipeline_runs (run_id, status, output_path, "
                "started_at, completed_at, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, run.get("status", "completed"), f"/out/{folder}",
                 run.get("started_at"), run.get("completed_at"),
                 run.get("created_at", run.get("completed_at"))),
            )
            if not with_event_table:
                continue
            for number, event in enumerate(run.get("events", [])):
                description, source, occurred = event
                connection.execute(
                    "INSERT INTO sigma_events (run_id, event_id, modality, "
                    "occurred_at, occurred_utc, source, description, recorded_at)"
                    " VALUES (?, ?, 'Mri', ?, ?, ?, ?, '2026-12-08T00:00:00')",
                    (folder, f"hash-{index}-{number}", occurred + "+00:00",
                     occurred, source, description),
                )
        connection.commit()
        connection.close()
        return db_path

    return _make


def event(description, source="ГБУЗ НСО ГКБ №1", occurred="2026-12-05T10:00:00"):
    return (description, source, occurred)


def test_counts_classes_from_the_event_log(make_db):
    db = make_db([{"completed_at": "2026-12-05T10:00:00+00:00",
                   "events": [event("glioblastoma"), event("normal"),
                              event("normal")]}])
    summary = build_summary(db, now=NOW)

    assert summary["studies_total"] == 3
    assert summary["detected_total"] == 1
    assert summary["by_class"] == {"glioblastoma": 1, "normal": 2}
    assert summary["normal_share"] == pytest.approx(2 / 3)


def test_splits_by_organization(make_db):
    db = make_db([{"completed_at": "2026-12-05T10:00:00+00:00",
                   "events": [event("glioblastoma", "ГКБ №1"),
                              event("normal", "ГКБ №1"),
                              event("tuberculosis", "НИИТ")]}])
    summary = build_summary(db, now=NOW)

    assert summary["by_organization"] == {
        "ГКБ №1": {"glioblastoma": 1, "normal": 1},
        "НИИТ": {"tuberculosis": 1},
    }


def test_event_without_organization_is_grouped_not_dropped(make_db):
    """Логин без закреплённой организации даёт пустой source — но счёт нужен."""
    db = make_db([{"completed_at": "2026-12-05T10:00:00+00:00",
                   "events": [event("normal", "")]}])
    summary = build_summary(db, now=NOW)

    assert summary["studies_total"] == 1
    assert summary["by_organization"] == {"организация не указана": {"normal": 1}}


def test_ignores_events_outside_the_window(make_db):
    db = make_db([{"completed_at": "2026-12-05T10:00:00+00:00",
                   "events": [event("normal"),
                              # 40 суток назад — вне тридцатидневного окна.
                              event("glioblastoma", occurred="2026-10-29T10:00:00")]}])
    summary = build_summary(db, now=NOW)

    assert summary["by_class"] == {"normal": 1}


def test_trend_is_ordered_oldest_first(make_db):
    db = make_db([{"completed_at": "2026-12-08T09:00:00+00:00",
                   "events": [event("normal", occurred="2026-12-08T09:00:00"),
                              # ~22 суток назад: самая старая из четырёх недель.
                              event("glioblastoma", occurred="2026-11-16T09:00:00"),
                              event("glioblastoma", occurred="2026-11-16T09:00:00")]}])
    summary = build_summary(db, now=NOW)

    assert summary["trend"] == [{"glioblastoma": 2}, {}, {}, {"normal": 1}]


def test_processing_time_is_per_study_not_per_run(make_db):
    # Прогон на 600 с с четырьмя исследованиями — 150 с на исследование,
    # то есть внутри порога, хотя сам прогон порог превышает.
    db = make_db([{"started_at": "2026-12-05T10:00:00+00:00",
                   "completed_at": "2026-12-05T10:10:00+00:00",
                   "events": [event("normal") for _ in range(4)]}])
    summary = build_summary(db, now=NOW)

    assert summary["processing"]["median_seconds"] == 150
    assert summary["processing"]["within_limit"] is True
    assert summary["processing"]["measured_on"] == 1


def test_run_over_the_limit_is_flagged(make_db):
    db = make_db([{"started_at": "2026-12-05T10:00:00+00:00",
                   "completed_at": "2026-12-05T10:20:00+00:00",
                   "events": [event("normal")]}])
    summary = build_summary(db, now=NOW)

    assert summary["processing"]["max_seconds"] == 1200
    assert summary["processing"]["within_limit"] is False


def test_counts_run_outcomes(make_db):
    db = make_db([
        {"status": "completed", "completed_at": "2026-12-05T10:00:00+00:00",
         "events": [event("normal")]},
        {"status": "failed", "created_at": "2026-12-06T10:00:00+00:00"},
        {"status": "stopped", "created_at": "2026-12-06T11:00:00+00:00"},
    ])
    summary = build_summary(db, now=NOW)

    assert summary["runs"] == {"completed": 1, "failed": 1}
    assert summary["studies_total"] == 1


def test_run_without_events_is_not_an_error(make_db):
    """Прогоны до появления интеграции событий не породили."""
    db = make_db([{"started_at": "2026-12-05T10:00:00+00:00",
                   "completed_at": "2026-12-05T10:05:00+00:00"}])
    summary = build_summary(db, now=NOW)

    assert summary["studies_total"] == 0
    assert summary["runs"]["completed"] == 1
    # Без событий знаменатель неизвестен, поэтому время не измеряем.
    assert summary["processing"]["median_seconds"] is None


def test_missing_event_table_is_not_an_error(make_db):
    """На машине, где интеграция ещё не разворачивалась, таблицы нет."""
    db = make_db([{"completed_at": "2026-12-05T10:00:00+00:00"}],
                 with_event_table=False)
    summary = build_summary(db, now=NOW)

    assert summary["studies_total"] == 0
    assert summary["runs"]["completed"] == 1


def test_empty_database_gives_zeros_not_a_crash(make_db):
    summary = build_summary(make_db([]), now=NOW)

    assert summary["studies_total"] == 0
    assert summary["normal_share"] is None
    assert summary["by_organization"] == {}


def test_period_covers_exactly_thirty_days(make_db):
    summary = build_summary(make_db([]), now=NOW)

    start = datetime.fromisoformat(summary["period"]["start"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(summary["period"]["end"].replace("Z", "+00:00"))
    assert end - start == timedelta(days=30)


def test_shared_output_folder_is_measured_once(make_db):
    """skip_existing и повторная обработка делят один каталог выдачи.

    События в нём от последнего прогона. Если брать время каждого, одно
    исследование войдёт в метрику столько раз, сколько раз его считали.
    """
    db = make_db([
        {"folder": "UPENN-001", "started_at": "2026-12-05T10:00:00+00:00",
         "completed_at": "2026-12-05T10:01:00+00:00"},
        {"folder": "UPENN-001", "started_at": "2026-12-06T10:00:00+00:00",
         "completed_at": "2026-12-06T10:02:00+00:00",
         "events": [event("glioblastoma")]},
    ])
    summary = build_summary(db, now=NOW)

    # Одно исследование, и время взято у последнего прогона каталога.
    assert summary["studies_total"] == 1
    assert summary["processing"]["measured_on"] == 1
    assert summary["processing"]["median_seconds"] == 120
    # Оба прогона состоялись и оба учтены как работа сервиса.
    assert summary["runs"]["completed"] == 2
