"""Остановка пайплайна, когда обрабатывать нечего.

ПМИ, таблица 7, шаг 2: «Обработка завершится на первом этапе». Сейчас
этап 03 при пустом входе пишет предупреждение и возвращается с кодом 0,
оркестратор видит успех и идёт дальше — прогон, не обработавший ни одного
пациента, выглядит полностью успешным.

Останавливаемся только когда полных сессий не осталось ВОВСЕ. Отдельные
потери остановкой не являются.
"""
import json
from pathlib import Path

from utils.stage_reports import (
    nothing_left_to_process,
    read_stage_statistics,
)


def _write(root: Path, relative: str, statistics: dict):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"statistics": statistics, "incomplete_data": []}),
                    encoding="utf-8")


STAGE_01 = "bids_organized/incomplete_data/01_reorganize_folders_incomplete_data.json"
STAGE_03 = "nifti/incomplete_data/03_convert_to_nifti_incomplete_data.json"


def test_no_complete_sessions_stops_the_pipeline(tmp_path):
    _write(tmp_path, STAGE_01, {"total_sessions": 1, "complete_sessions": 0})

    reason = nothing_left_to_process(tmp_path, "stage_01_reorganize")

    assert reason is not None
    assert "ни одной полной сессии" in reason


def test_partial_losses_do_not_stop_the_pipeline(tmp_path):
    """Девять неполных из пятисот — не повод бросать прогон."""
    _write(tmp_path, STAGE_01, {"total_sessions": 513, "complete_sessions": 504})

    assert nothing_left_to_process(tmp_path, "stage_01_reorganize") is None


def test_everything_complete_does_not_stop(tmp_path):
    _write(tmp_path, STAGE_01, {"total_sessions": 1, "complete_sessions": 1})

    assert nothing_left_to_process(tmp_path, "stage_01_reorganize") is None


def test_an_empty_input_does_not_stop_on_its_own(tmp_path):
    """Ноль на входе — повод разбираться с данными, а не отдельный случай
    остановки: останавливаться уже не с чего."""
    _write(tmp_path, STAGE_01, {"total_sessions": 0, "complete_sessions": 0})

    assert nothing_left_to_process(tmp_path, "stage_01_reorganize") is None


def test_a_missing_report_is_not_a_stop(tmp_path):
    """Отчёта нет — значит этап его не пишет или не дошёл до конца.
    Останавливать пайплайн на незнании нельзя."""
    assert nothing_left_to_process(tmp_path, "stage_01_reorganize") is None


def test_a_stage_without_a_report_is_never_a_stop(tmp_path):
    """У 07 и 08 отчётов нет вовсе."""
    assert nothing_left_to_process(tmp_path, "stage_07_inverse_transform") is None


def test_the_rule_applies_to_later_stages_too(tmp_path):
    """Правило общее: после любого этапа может не остаться данных."""
    _write(tmp_path, STAGE_03, {"total_sessions": 4, "complete_sessions": 0})

    reason = nothing_left_to_process(tmp_path, "stage_03_convert")

    assert reason is not None
    assert "03_convert" in reason


def test_statistics_are_read_back(tmp_path):
    _write(tmp_path, STAGE_01, {"total_sessions": 10, "complete_sessions": 7})

    stats = read_stage_statistics(tmp_path, "01_reorganize")

    assert stats["complete_sessions"] == 7


def test_a_broken_report_reads_as_absent(tmp_path):
    path = tmp_path / STAGE_01
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ не json", encoding="utf-8")

    assert read_stage_statistics(tmp_path, "01_reorganize") is None
    assert nothing_left_to_process(tmp_path, "stage_01_reorganize") is None
