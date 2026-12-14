"""Выбор записи реестра на сессию для обеих вкладок динамики.

Реестр хранит ОДНУ СТРОКУ НА (исследование, датасет Kappa) — это KI-084, а не
дубликаты. Один и тот же человек, обработанный в июле в датасет 158 и сегодня
в 338, имеет две строки на каждую сессию, и у пришедшей из Kappa
`pipeline_run_id` пустой: локального прогона за ней нет, файлов тоже.

Обе вкладки динамики дедуплицировали по `bids_id`, оставляя ПЕРВУЮ запись.
Первой оказывалась как раз безпрогонная, прогон не находился, сессия
выбрасывалась — и у пациента с тремя сессиями вкладка траекторий отвечала 404
«нет масок», а попарная молча отдавала пустой список пар.
"""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

from app import _sessions_with_runs


def _record(bids_id, scan_date, run_id, dataset_id=None, created_at=None):
    return {"bids_id": bids_id, "scan_date": scan_date,
            "pipeline_run_id": run_id, "lesion_type": "multiple_sclerosis",
            "kappa_dataset_id": dataset_id, "created_at": created_at}


def _runs(**by_id):
    """Подставной get_pipeline_run: знает только перечисленные прогоны."""
    def _get(db, run_id):
        path = by_id.get(run_id)
        return SimpleNamespace(output_path=path) if path else None
    return _get


def test_a_session_with_a_local_run_wins_over_a_kappa_only_row():
    """Главный случай: пациент уже был в реестре из Kappa, потом обработан локально."""
    records = [
        _record("sub-003_ses-001", "20211026", None, 158),
        _record("sub-003_ses-001", "20211026", "run-new", 338),
    ]

    with patch("app.get_pipeline_run", _runs(**{"run-new": "/out"})):
        chosen = _sessions_with_runs(records, db=None)

    assert [r["pipeline_run_id"] for r in chosen] == ["run-new"]


def test_the_kappa_row_wins_nothing_even_when_it_comes_first():
    """Порядок в реестре не должен решать: безпрогонная строка идёт первой."""
    records = [
        _record("sub-003_ses-002", "20220409", None, 158),
        _record("sub-003_ses-002", "20220409", None, 350),
        _record("sub-003_ses-002", "20220409", "run-new", 338),
    ]

    with patch("app.get_pipeline_run", _runs(**{"run-new": "/out"})):
        chosen = _sessions_with_runs(records, db=None)

    assert len(chosen) == 1 and chosen[0]["pipeline_run_id"] == "run-new"


def test_sessions_come_back_in_time_order():
    records = [
        _record("sub-003_ses-003", "20230617", "r3"),
        _record("sub-003_ses-001", "20211026", "r1"),
        _record("sub-003_ses-002", "20220409", "r2"),
    ]

    with patch("app.get_pipeline_run", _runs(r1="/o", r2="/o", r3="/o")):
        chosen = _sessions_with_runs(records, db=None)

    assert [r["bids_id"] for r in chosen] == [
        "sub-003_ses-001", "sub-003_ses-002", "sub-003_ses-003"]


def test_the_newest_local_run_wins_when_a_session_was_processed_twice():
    """Пересчёт той же сессии: смотреть надо на свежий прогон."""
    records = [
        _record("sub-003_ses-001", "20211026", "run-old",
                created_at="2026-07-15 12:16:56"),
        _record("sub-003_ses-001", "20211026", "run-new",
                created_at="2026-12-14 11:17:33"),
    ]

    with patch("app.get_pipeline_run", _runs(**{"run-old": "/old", "run-new": "/new"})):
        chosen = _sessions_with_runs(records, db=None)

    assert [r["pipeline_run_id"] for r in chosen] == ["run-new"]


def test_a_run_id_that_does_not_resolve_is_not_preferred():
    """Строка с прогоном, которого уже нет в базе, не лучше безпрогонной."""
    records = [
        _record("sub-003_ses-001", "20211026", "run-deleted"),
        _record("sub-003_ses-001", "20211026", "run-alive"),
    ]

    with patch("app.get_pipeline_run", _runs(**{"run-alive": "/out"})):
        chosen = _sessions_with_runs(records, db=None)

    assert [r["pipeline_run_id"] for r in chosen] == ["run-alive"]


def test_a_session_with_no_resolvable_run_is_still_returned():
    """Решение «пропустить» принимает вызывающий: ему нужно знать о сессии,
    чтобы сказать «нет масок», а не делать вид, что сессии не было."""
    records = [_record("sub-003_ses-001", "20211026", None, 158)]

    with patch("app.get_pipeline_run", _runs()):
        chosen = _sessions_with_runs(records, db=None)

    assert len(chosen) == 1 and chosen[0]["pipeline_run_id"] is None


def test_records_without_a_bids_id_are_dropped():
    records = [_record("", "20211026", "r1"), _record("sub-003_ses-001", "20211026", "r1")]

    with patch("app.get_pipeline_run", _runs(r1="/o")):
        assert len(_sessions_with_runs(records, db=None)) == 1
