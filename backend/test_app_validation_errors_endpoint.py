"""Эндпоинт отчёта об отклонённых входных файлах (ПМИ, таблица 19)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def _run(output_path):
    return SimpleNamespace(run_id="run-1", output_path=str(output_path))


def _write_report(output_path, rejected):
    bids = Path(output_path) / "bids_organized"
    bids.mkdir(parents=True, exist_ok=True)
    (bids / "01_validation_errors.json").write_text(json.dumps({
        "timestamp": "2026-11-23 17:00:00",
        "stage": "01_reorganize_folders",
        "total_rejected": len(rejected),
        "rejected_files": rejected,
    }), encoding="utf-8")


def test_a_rejected_file_reaches_the_client(tmp_path):
    _write_report(tmp_path, [{
        "patient_id": "sub-001", "session_id": "ses-001", "modality": "t1",
        "file": "broken_0.dcm", "path": "/in/broken_0.dcm",
        "reason": "Файл не является DICOM: отсутствует префикс DICM или метаинформация файла",
    }])
    with patch("app.get_pipeline_run", return_value=_run(tmp_path)):
        response = client.get("/api/validation-errors/run-1")

    assert response.status_code == 200
    body = response.json()
    assert body["total_rejected"] == 1
    assert body["rejected_files"][0]["file"] == "broken_0.dcm"
    assert "не является DICOM" in body["rejected_files"][0]["reason"]


def test_a_passed_check_is_an_empty_list_not_a_404(tmp_path):
    """Отчёт с нулём отклонённых — это «проверка прошла», и так и читается."""
    _write_report(tmp_path, [])
    with patch("app.get_pipeline_run", return_value=_run(tmp_path)):
        response = client.get("/api/validation-errors/run-1")

    assert response.status_code == 200
    assert response.json() == {
        "total_rejected": 0, "rejected_files": [],
        "timestamp": "2026-11-23 17:00:00",
    }


def test_a_run_without_a_report_is_404(tmp_path):
    """Прогон старше проверки: отчёта нет, и выдумывать нули нельзя."""
    with patch("app.get_pipeline_run", return_value=_run(tmp_path)):
        response = client.get("/api/validation-errors/run-1")

    assert response.status_code == 404


def test_an_unknown_run_is_404():
    with patch("app.get_pipeline_run", return_value=None):
        response = client.get("/api/validation-errors/nope")

    assert response.status_code == 404
