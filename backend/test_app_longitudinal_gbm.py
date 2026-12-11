"""Динамика поражения между сессиями для глиобластомы.

ПМИ, таблица 13: по серии из двух исследований одного пациента должна быть
сформирована количественная оценка изменения объёма очага, соответствующая
направлению заложенной динамики.

У РС динамика считается сопоставлением отдельных очагов (/diff). У ГБМ
очаг один, и мерой изменения служит объём по клиническим классам из
отчёта этапа 06 — отсюда отдельный эндпоинт /volume-diff.
"""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient

from app import app, pipeline_manager

client = TestClient(app)


def _record(bids_id, scan_date, run_id):
    return {
        "bids_id": bids_id,
        "scan_date": scan_date,
        "pipeline_run_id": run_id,
        "lesion_type": "glioblastoma",
    }


def _run(output_path="/fake/output"):
    return SimpleNamespace(output_path=output_path)


def _volume_report(session_id, core, ce_pos=None, ce_neg=None, edema=None,
                   patient="sub-001"):
    """Отчёт в том виде, в каком его отдаёт pipeline_manager.get_volume_reports."""
    def block(value):
        return {"voxel_count": int(value * 1000), "volume_mm3": value * 1000.0,
                "volume_cm3": value}

    clinical = {"tumor_core": block(core)}
    if ce_pos is not None:
        clinical["ce_positive"] = block(ce_pos)
    if ce_neg is not None:
        clinical["ce_negative"] = block(ce_neg)
    if edema is not None:
        clinical["edema"] = block(edema)
    return {
        "mask_file": f"{patient}_{session_id}_t1_segmask.nii.gz",
        "patient_id": patient,
        "session_id": session_id,
        "report_data": {"total_tumor": block(core), "clinical": clinical},
        "report_text": "",
    }


# --- точки ряда -------------------------------------------------------------

def test_gbm_points_come_from_the_volume_reports():
    records = [
        _record("sub-001_ses-001", "2024-01-10", "run-1"),
        _record("sub-001_ses-002", "2024-07-15", "run-1"),
    ]
    reports = [
        _volume_report("ses-001", core=5.0, ce_pos=4.0, ce_neg=1.0, edema=50.0),
        _volume_report("ses-002", core=8.0, ce_pos=6.5, ce_neg=1.5, edema=60.0),
    ]
    with patch("app.find_by_patient_id", return_value=records), \
         patch("app.get_pipeline_run", return_value=_run()), \
         patch.object(pipeline_manager, "get_volume_reports", return_value=reports):
        response = client.get("/api/longitudinal/sub-001?lesion_type=glioblastoma")

    assert response.status_code == 200
    body = response.json()
    assert body["lesion_type"] == "glioblastoma"
    assert [p["session_id"] for p in body["points"]] == ["ses-001", "ses-002"]
    first = body["points"][0]
    assert first["total_volume_cm3"] == 5.0        # основная линия графика
    assert first["tumor_core_cm3"] == 5.0
    assert first["ce_positive_cm3"] == 4.0
    assert first["ce_negative_cm3"] == 1.0
    assert first["edema_cm3"] == 50.0


def test_a_report_without_the_clinical_block_falls_back_to_total_tumor():
    """Отчёты старых прогонов несут только total_tumor."""
    records = [
        _record("sub-001_ses-001", "2024-01-10", "run-1"),
        _record("sub-001_ses-002", "2024-07-15", "run-1"),
    ]
    old = _volume_report("ses-001", core=3.0)
    del old["report_data"]["clinical"]
    reports = [old, _volume_report("ses-002", core=4.0)]
    with patch("app.find_by_patient_id", return_value=records), \
         patch("app.get_pipeline_run", return_value=_run()), \
         patch.object(pipeline_manager, "get_volume_reports", return_value=reports):
        response = client.get("/api/longitudinal/sub-001?lesion_type=glioblastoma")

    assert response.status_code == 200
    assert response.json()["points"][0]["total_volume_cm3"] == 3.0


def test_one_session_is_not_a_series():
    records = [_record("sub-001_ses-001", "2024-01-10", "run-1")]
    with patch("app.find_by_patient_id", return_value=records), \
         patch("app.get_pipeline_run", return_value=_run()), \
         patch.object(pipeline_manager, "get_volume_reports",
                      return_value=[_volume_report("ses-001", core=5.0)]):
        response = client.get("/api/longitudinal/sub-001?lesion_type=glioblastoma")

    assert response.status_code == 404


# --- динамика объёмов -------------------------------------------------------

def test_growth_between_two_sessions_is_quantified():
    records = [
        _record("sub-001_ses-001", "2024-01-10", "run-1"),
        _record("sub-001_ses-002", "2024-07-15", "run-1"),
    ]
    reports = [
        _volume_report("ses-001", core=5.0, ce_pos=4.0, ce_neg=1.0, edema=50.0),
        _volume_report("ses-002", core=8.0, ce_pos=6.5, ce_neg=1.5, edema=60.0),
    ]
    with patch("app.find_by_patient_id", return_value=records), \
         patch("app.get_pipeline_run", return_value=_run()), \
         patch.object(pipeline_manager, "get_volume_reports", return_value=reports):
        response = client.get(
            "/api/longitudinal/sub-001/volume-diff?lesion_type=glioblastoma")

    assert response.status_code == 200
    body = response.json()
    assert len(body["pairs"]) == 1
    pair = body["pairs"][0]
    assert pair["from_session_id"] == "ses-001"
    assert pair["to_session_id"] == "ses-002"
    assert pair["from_scan_date"] == "2024-01-10"
    assert pair["to_scan_date"] == "2024-07-15"

    core = next(c for c in pair["classes"] if c["name"] == "tumor_core")
    assert core["from_cm3"] == 5.0
    assert core["to_cm3"] == 8.0
    assert core["delta_cm3"] == 3.0
    assert core["delta_percent"] == 60.0
    assert core["direction"] == "growth"
    assert "опухоль" in core["name_ru"].lower()


def test_reduction_is_reported_as_reduction():
    records = [
        _record("sub-001_ses-001", "2024-01-10", "run-1"),
        _record("sub-001_ses-002", "2024-07-15", "run-1"),
    ]
    reports = [
        _volume_report("ses-001", core=10.0),
        _volume_report("ses-002", core=4.0),
    ]
    with patch("app.find_by_patient_id", return_value=records), \
         patch("app.get_pipeline_run", return_value=_run()), \
         patch.object(pipeline_manager, "get_volume_reports", return_value=reports):
        response = client.get(
            "/api/longitudinal/sub-001/volume-diff?lesion_type=glioblastoma")

    core = next(c for c in response.json()["pairs"][0]["classes"]
                if c["name"] == "tumor_core")
    assert core["delta_cm3"] == -6.0
    assert core["delta_percent"] == -60.0
    assert core["direction"] == "reduction"


def test_an_unchanged_volume_is_stable():
    records = [
        _record("sub-001_ses-001", "2024-01-10", "run-1"),
        _record("sub-001_ses-002", "2024-07-15", "run-1"),
    ]
    reports = [
        _volume_report("ses-001", core=7.0),
        _volume_report("ses-002", core=7.0),
    ]
    with patch("app.find_by_patient_id", return_value=records), \
         patch("app.get_pipeline_run", return_value=_run()), \
         patch.object(pipeline_manager, "get_volume_reports", return_value=reports):
        response = client.get(
            "/api/longitudinal/sub-001/volume-diff?lesion_type=glioblastoma")

    core = next(c for c in response.json()["pairs"][0]["classes"]
                if c["name"] == "tumor_core")
    assert core["delta_cm3"] == 0.0
    assert core["direction"] == "stable"


def test_growth_from_zero_has_no_percentage():
    """Деления на ноль не будет: процент не определён, абсолютная разница есть."""
    records = [
        _record("sub-001_ses-001", "2024-01-10", "run-1"),
        _record("sub-001_ses-002", "2024-07-15", "run-1"),
    ]
    reports = [
        _volume_report("ses-001", core=0.0),
        _volume_report("ses-002", core=2.5),
    ]
    with patch("app.find_by_patient_id", return_value=records), \
         patch("app.get_pipeline_run", return_value=_run()), \
         patch.object(pipeline_manager, "get_volume_reports", return_value=reports):
        response = client.get(
            "/api/longitudinal/sub-001/volume-diff?lesion_type=glioblastoma")

    core = next(c for c in response.json()["pairs"][0]["classes"]
                if c["name"] == "tumor_core")
    assert core["delta_percent"] is None
    assert core["delta_cm3"] == 2.5
    assert core["direction"] == "growth"


def test_three_sessions_give_two_adjacent_pairs():
    records = [
        _record("sub-001_ses-001", "2024-01-10", "run-1"),
        _record("sub-001_ses-002", "2024-04-10", "run-1"),
        _record("sub-001_ses-003", "2024-07-15", "run-1"),
    ]
    reports = [
        _volume_report("ses-001", core=5.0),
        _volume_report("ses-002", core=6.0),
        _volume_report("ses-003", core=3.0),
    ]
    with patch("app.find_by_patient_id", return_value=records), \
         patch("app.get_pipeline_run", return_value=_run()), \
         patch.object(pipeline_manager, "get_volume_reports", return_value=reports):
        response = client.get(
            "/api/longitudinal/sub-001/volume-diff?lesion_type=glioblastoma")

    pairs = response.json()["pairs"]
    assert [(p["from_session_id"], p["to_session_id"]) for p in pairs] == [
        ("ses-001", "ses-002"), ("ses-002", "ses-003")]
    directions = [next(c["direction"] for c in p["classes"]
                       if c["name"] == "tumor_core") for p in pairs]
    assert directions == ["growth", "reduction"]


def test_volume_diff_needs_two_sessions():
    records = [_record("sub-001_ses-001", "2024-01-10", "run-1")]
    with patch("app.find_by_patient_id", return_value=records), \
         patch("app.get_pipeline_run", return_value=_run()), \
         patch.object(pipeline_manager, "get_volume_reports",
                      return_value=[_volume_report("ses-001", core=5.0)]):
        response = client.get(
            "/api/longitudinal/sub-001/volume-diff?lesion_type=glioblastoma")

    assert response.status_code == 404
