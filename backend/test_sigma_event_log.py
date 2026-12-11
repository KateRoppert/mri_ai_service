"""Тесты журнала событий СИГМЫ."""
import sqlite3

import pytest

from sigma_event_log import read_events, record_events, to_utc_text


def event(identifier="hash-1", description="glioblastoma",
          timestamp="2026-12-01T15:47:41+07:00", source="ФЦН"):
    return {"Id": identifier, "modality": "Mri", "timestamp": timestamp,
            "source": source, "description": description}


@pytest.fixture
def db(tmp_path):
    return tmp_path / "test.db"


def test_creates_its_table_on_first_write(db):
    """База может существовать без таблицы: интеграция появилась позже неё."""
    assert record_events(db, "run-1", [event()]) == 1
    assert len(read_events(db, "2026-01-01T00:00:00")) == 1


def test_rewriting_a_run_replaces_its_events(db):
    """Возобновлённый прогон пишет события второй раз — дубликатов быть не должно."""
    record_events(db, "run-1", [event(), event("hash-2")])
    record_events(db, "run-1", [event()])

    assert len(read_events(db, "2026-01-01T00:00:00")) == 1


def test_rewriting_a_run_leaves_other_runs_alone(db):
    record_events(db, "run-1", [event()])
    record_events(db, "run-2", [event("hash-2")])
    record_events(db, "run-1", [])

    rows = read_events(db, "2026-01-01T00:00:00")
    assert [row["run_id"] for row in rows] == ["run-2"]


def test_reading_never_returns_the_identifier(db):
    """`Id` — солёный хеш больничного номера; панель его не показывает."""
    record_events(db, "run-1", [event()])

    assert "event_id" not in read_events(db, "2026-01-01T00:00:00")[0]


def test_local_time_is_normalised_for_comparison():
    """Иначе «10:00+07:00» строкой больше «23:00Z», хотя наступило раньше."""
    local = to_utc_text("2026-12-02T10:00:00+07:00")
    earlier_utc = to_utc_text("2026-12-01T23:00:00Z")

    assert local == "2026-12-02T03:00:00"
    assert local > earlier_utc


def test_naive_timestamp_is_read_as_utc():
    assert to_utc_text("2026-12-01T10:00:00") == "2026-12-01T10:00:00"


def test_window_filter_uses_normalised_time(db):
    record_events(db, "run-1", [
        event(timestamp="2026-12-02T10:00:00+07:00"),   # 03:00 UTC
        event("hash-2", timestamp="2026-12-01T23:00:00Z"),
    ])

    rows = read_events(db, "2026-12-02T00:00:00")
    assert [row["occurred_utc"] for row in rows] == ["2026-12-02T03:00:00"]


def test_unreadable_timestamp_does_not_hide_the_event(db):
    """Событие с битой отметкой должно быть видно, а не выпасть из отчётности."""
    record_events(db, "run-1", [event(timestamp="не дата")])

    assert len(read_events(db, "2026-01-01T00:00:00")) == 1


def test_empty_run_id_is_refused(db):
    assert record_events(db, "", [event()]) == 0


def test_write_failure_is_not_raised(tmp_path):
    """Прогон уже состоялся — журнал не имеет права его уронить."""
    unwritable = tmp_path / "missing-dir" / "test.db"

    assert record_events(unwritable, "run-1", [event()]) == 0


def test_reading_a_database_without_the_table_is_empty(db):
    sqlite3.connect(db).close()

    assert read_events(db, "2026-01-01T00:00:00") == []


def test_a_path_that_is_not_a_file_gives_no_database(tmp_path):
    """Запуск без веба не должен создавать базу ради журнала."""
    from sigma_event_log import existing_db

    assert existing_db(None) is None
    assert existing_db("") is None
    assert existing_db(tmp_path / "нет.db") is None


def test_an_existing_database_is_returned(db):
    from sigma_event_log import existing_db

    sqlite3.connect(db).close()
    assert existing_db(db) == db
