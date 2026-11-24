"""Сколько сессий вошло в этап и сколько вышло полными.

ПМИ, таблица 5: «сверить состав и количество полученных NIfTI-файлов с
составом исходных серий DICOM». Считать заново ничего не нужно — каждый
этап уже прогоняет InputOutputValidator и кладёт итог в свой
*_incomplete_data.json. Здесь только достаётся и раскладывается по номерам
этапов, как их показывает интерфейс.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pipeline_manager import PipelineManager

REPORTS = {
    "bids_organized/incomplete_data/01_reorganize_folders_incomplete_data.json": {
        "complete_sessions": 513, "total_sessions": 559,
        "complete_patients": 503, "total_patients": 549,
        "success_rate_percent": 91.8},
    "nifti/incomplete_data/03_convert_to_nifti_incomplete_data.json": {
        "complete_sessions": 504, "total_sessions": 513,
        "complete_patients": 504, "total_patients": 513,
        "success_rate_percent": 98.25},
    "quality_reports/incomplete_data/04_assess_quality_incomplete_data.json": {
        "complete_sessions": 504, "total_sessions": 504,
        "complete_patients": 504, "total_patients": 504,
        "success_rate_percent": 100.0},
    "preprocessed/incomplete_data/preprocessing_incomplete_data.json": {
        "complete_sessions": 502, "total_sessions": 504,
        "complete_patients": 502, "total_patients": 504,
        "success_rate_percent": 99.6},
    "segmentation/incomplete_data/segmentation_incomplete_data.json": {
        "complete_sessions": 502, "total_sessions": 503,
        "complete_patients": 502, "total_patients": 503,
        "success_rate_percent": 99.8},
}


def _write_reports(root: Path, only=None):
    for relative, stats in REPORTS.items():
        if only is not None and relative not in only:
            continue
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "timestamp": "2026-11-24 12:00:00",
            "statistics": stats,
            "incomplete_data": [],
        }), encoding="utf-8")


def test_statistics_are_keyed_by_the_displayed_stage_number(tmp_path):
    """Оркестратор пишет 01/03/04/05/06, интерфейс показывает 1-5."""
    _write_reports(tmp_path)
    pm = PipelineManager()

    stats = pm.get_stage_statistics(str(tmp_path))

    assert sorted(stats) == [1, 2, 3, 4, 5]
    assert stats[1]["complete_sessions"] == 513     # 01 реорганизация
    assert stats[2]["complete_sessions"] == 504     # 03 NIfTI
    assert stats[5]["complete_sessions"] == 502     # 06 сегментация


def test_the_chain_of_losses_is_visible(tmp_path):
    _write_reports(tmp_path)
    pm = PipelineManager()

    stats = pm.get_stage_statistics(str(tmp_path))

    assert [(stats[n]["complete_sessions"], stats[n]["total_sessions"])
            for n in sorted(stats)] == [
        (513, 559), (504, 513), (504, 504), (502, 504), (502, 503)]


def test_a_stage_that_lost_nothing_is_marked_so(tmp_path):
    _write_reports(tmp_path)
    pm = PipelineManager()

    stats = pm.get_stage_statistics(str(tmp_path))

    assert stats[3]["lost_sessions"] == 0           # 504 из 504
    assert stats[2]["lost_sessions"] == 9           # 504 из 513


def test_stages_without_a_report_are_absent_not_zero(tmp_path):
    """Этапы 07 и 08 отчёта не пишут. Ноль прочитался бы как «всё потеряно»."""
    _write_reports(tmp_path, only=[
        "bids_organized/incomplete_data/01_reorganize_folders_incomplete_data.json"])
    pm = PipelineManager()

    stats = pm.get_stage_statistics(str(tmp_path))

    assert sorted(stats) == [1]
    assert 6 not in stats and 7 not in stats


def test_a_missing_run_directory_is_empty_not_an_error(tmp_path):
    pm = PipelineManager()

    assert pm.get_stage_statistics(str(tmp_path / "absent")) == {}


def test_a_broken_report_is_skipped_not_fatal(tmp_path):
    """Один нечитаемый отчёт не должен прятать остальные четыре."""
    _write_reports(tmp_path)
    broken = tmp_path / "nifti/incomplete_data/03_convert_to_nifti_incomplete_data.json"
    broken.write_text("{ не json", encoding="utf-8")
    pm = PipelineManager()

    stats = pm.get_stage_statistics(str(tmp_path))

    assert 2 not in stats
    assert sorted(stats) == [1, 3, 4, 5]


def test_a_report_without_statistics_is_skipped(tmp_path):
    _write_reports(tmp_path)
    path = tmp_path / "preprocessed/incomplete_data/preprocessing_incomplete_data.json"
    path.write_text(json.dumps({"timestamp": "x", "incomplete_data": []}),
                    encoding="utf-8")
    pm = PipelineManager()

    stats = pm.get_stage_statistics(str(tmp_path))

    assert 4 not in stats


# --- эндпоинт ---------------------------------------------------------------

def test_the_endpoint_returns_stages_in_order(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import patch

    from fastapi.testclient import TestClient

    from app import app

    client = TestClient(app)
    _write_reports(tmp_path)
    run = SimpleNamespace(run_id="run-1", output_path=str(tmp_path))

    with patch("app.get_pipeline_run", return_value=run):
        response = client.get("/api/stage-statistics/run-1")

    assert response.status_code == 200
    stages = response.json()["stages"]
    assert [s["stage_number"] for s in stages] == [1, 2, 3, 4, 5]
    assert stages[1]["stage"] == "03_convert"
    assert stages[1]["lost_sessions"] == 9


def test_the_endpoint_is_404_for_an_unknown_run():
    from unittest.mock import patch

    from fastapi.testclient import TestClient

    from app import app

    with patch("app.get_pipeline_run", return_value=None):
        response = TestClient(app).get("/api/stage-statistics/nope")

    assert response.status_code == 404
