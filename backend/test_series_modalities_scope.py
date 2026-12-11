"""Область видимости и причина попадания в очередь («Серии и модальности»).

ПМИ, таблица 4, шаг 3: врач должен видеть, какой серии какая модальность
присвоена — по КАЖДОЙ серии, а не только у проблемных пациентов. Поэтому у
запроса появилась область: `review` (как было, только требующие внимания) и
`all` (все сессии прогона).

Просмотр не должен ничего менять: гашение одноразового флага
manually_reviewed привязано только к области `review`.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pipeline_manager import PipelineManager


def _write_mapping(output_dir: Path, patients: dict):
    bids_dir = output_dir / "bids_organized"
    bids_dir.mkdir(parents=True, exist_ok=True)
    mapping = {"patients": patients, "output_dir": str(bids_dir),
               "created_at": "x", "updated_at": "x"}
    (bids_dir / "dataset_mapping.json").write_text(
        json.dumps(mapping), encoding="utf-8")


def _read_mapping(output_dir: Path) -> dict:
    return json.loads(
        (output_dir / "bids_organized" / "dataset_mapping.json").read_text(
            encoding="utf-8"))


FULL = {"t1": {"series_description": "t1_mprage", "original_path": "/raw/t1",
               "slice_count": 192},
        "t1c": {"series_description": "t1_mprage+C", "original_path": "/raw/t1c",
                "slice_count": 192},
        "t2": {"series_description": "t2_tse", "original_path": "/raw/t2",
               "slice_count": 360},
        "t2fl": {"series_description": "t2_flair", "original_path": "/raw/fl",
                 "slice_count": 140}}

ALTERNATIVE = {"original_path": "/raw/alt", "series_description": "t1_alt",
               "slice_count": 190, "detected_modality": "t1",
               "reason": "lost_deduplication"}

UNRECOGNIZED = {"original_path": "/raw/loc", "series_description": "localizer",
                "slice_count": 15, "detected_modality": None,
                "reason": "unrecognized"}


def _dataset(tmp_path):
    _write_mapping(tmp_path, {
        "sub-001": {"original_id": "P1", "sessions": {
            # благополучная: ничего решать не нужно
            "ses-001": {"original_date": "20230101", "status": "complete",
                        "series": dict(FULL), "excluded_series": []},
        }},
        "sub-002": {"original_id": "P2", "sessions": {
            "ses-001": {"original_date": "20230102", "status": "incomplete",
                        "series": {"t1": FULL["t1"]},
                        "excluded_series": [UNRECOGNIZED]},
        }},
        "sub-003": {"original_id": "P3", "sessions": {
            "ses-001": {"original_date": "20230103", "status": "complete",
                        "series": dict(FULL), "excluded_series": [ALTERNATIVE]},
        }},
        "sub-004": {"original_id": "P4", "sessions": {
            "ses-001": {"original_date": "20230104", "status": "discarded",
                        "series": {"t1": FULL["t1"]}, "excluded_series": []},
        }},
    })
    return PipelineManager()


def _by_key(rows):
    return {f"{r['patient_id']}/{r['session_id']}": r for r in rows}


# --- область видимости ------------------------------------------------------

def test_review_scope_keeps_the_previous_behaviour(tmp_path):
    """Благополучная сессия в очередь не попадает, как и раньше."""
    pm = _dataset(tmp_path)

    rows = _by_key(pm.get_incomplete_patients(str(tmp_path)))

    assert "sub-001/ses-001" not in rows
    assert set(rows) == {"sub-002/ses-001", "sub-003/ses-001", "sub-004/ses-001"}


def test_all_scope_returns_every_session(tmp_path):
    pm = _dataset(tmp_path)

    rows = _by_key(pm.get_incomplete_patients(str(tmp_path), scope="all"))

    assert len(rows) == 4
    assert "sub-001/ses-001" in rows


# --- причина попадания в очередь --------------------------------------------

def test_every_row_says_why_it_needs_attention(tmp_path):
    pm = _dataset(tmp_path)

    rows = _by_key(pm.get_incomplete_patients(str(tmp_path), scope="all"))

    assert rows["sub-001/ses-001"]["review_reason"] is None
    assert rows["sub-002/ses-001"]["review_reason"] == "incomplete"
    assert rows["sub-003/ses-001"]["review_reason"] == "alternatives"
    assert rows["sub-004/ses-001"]["review_reason"] == "discarded"


def test_a_terminal_decision_outranks_incompleteness(tmp_path):
    """Отброшенная сессия внимания не требует: решение по ней уже принято."""
    _write_mapping(tmp_path, {"sub-001": {"original_id": "P1", "sessions": {
        "ses-001": {"original_date": "20230101", "status": "discarded",
                    "series": {"t1": FULL["t1"]},
                    "excluded_series": [UNRECOGNIZED]},
    }}})
    pm = PipelineManager()

    rows = pm.get_incomplete_patients(str(tmp_path), scope="all")

    assert rows[0]["review_reason"] == "discarded"


# --- просмотр не меняет состояние -------------------------------------------

def test_browsing_all_does_not_spend_the_one_shot_flag(tmp_path):
    """Иначе врач, пролистав список, потерял бы подтверждение «стала полной»."""
    _write_mapping(tmp_path, {"sub-001": {"original_id": "P1", "sessions": {
        "ses-001": {"original_date": "20230101", "status": "complete",
                    "series": dict(FULL), "excluded_series": [],
                    "manually_reviewed": True},
    }}})
    pm = PipelineManager()

    pm.get_incomplete_patients(str(tmp_path), scope="all")

    session = _read_mapping(tmp_path)["patients"]["sub-001"]["sessions"]["ses-001"]
    assert session["manually_reviewed"] is True


def test_the_review_scope_still_spends_it(tmp_path):
    _write_mapping(tmp_path, {"sub-001": {"original_id": "P1", "sessions": {
        "ses-001": {"original_date": "20230101", "status": "complete",
                    "series": dict(FULL), "excluded_series": [],
                    "manually_reviewed": True},
    }}})
    pm = PipelineManager()

    rows = pm.get_incomplete_patients(str(tmp_path))

    assert rows[0]["review_reason"] == "reviewed"
    session = _read_mapping(tmp_path)["patients"]["sub-001"]["sessions"]["ses-001"]
    assert session["manually_reviewed"] is False


# --- полный состав серий ----------------------------------------------------

def test_all_series_carries_every_assignment(tmp_path):
    """Таблица сопоставления строится по этому полю, а не по selected."""
    pm = _dataset(tmp_path)

    rows = _by_key(pm.get_incomplete_patients(str(tmp_path), scope="all"))
    series = {s["modality"]: s for s in rows["sub-001/ses-001"]["all_series"]}

    assert set(series) == {"t1", "t1c", "t2", "t2fl"}
    assert series["t2"]["series_description"] == "t2_tse"
    assert series["t2"]["slice_count"] == 360
    assert series["t2"]["required"] is True


def test_a_modality_outside_the_required_set_is_still_shown(tmp_path):
    """У РС t1c не обязателен, но присвоенную серию врач должен видеть."""
    _write_mapping(tmp_path, {"sub-001": {"original_id": "P1", "sessions": {
        "ses-001": {"original_date": "20230101", "status": "complete",
                    "series": {"t1": FULL["t1"], "t2": FULL["t2"],
                               "t2fl": FULL["t2fl"], "t1c": FULL["t1c"]},
                    "excluded_series": []},
    }}})
    pm = PipelineManager()

    rows = pm.get_incomplete_patients(
        str(tmp_path), lesion_type="multiple_sclerosis", scope="all")
    series = {s["modality"]: s for s in rows[0]["all_series"]}

    assert "t1c" in series
    assert series["t1c"]["required"] is False
    assert series["t1"]["required"] is True
    # selected остаётся как был — только обязательные
    assert all(s["modality"] != "t1c" for s in rows[0]["selected"])


# --- эндпоинт ---------------------------------------------------------------

def test_the_endpoint_passes_the_scope_through(tmp_path):
    """Тонкая, но легко забываемая проводка: ручка -> менеджер."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from fastapi.testclient import TestClient

    from app import app

    client = TestClient(app)
    _dataset(tmp_path)
    run = SimpleNamespace(run_id="run-1", output_path=str(tmp_path),
                          lesion_type="glioblastoma", queued_requeue_at=None)

    with patch("app.get_pipeline_run", return_value=run), \
         patch("app.get_active_run_by_output_path", return_value=None):
        review = client.get("/api/incomplete-patients/run-1")
        everything = client.get("/api/incomplete-patients/run-1?scope=all")

    assert review.status_code == 200 and everything.status_code == 200
    assert review.json()["total"] == 3
    assert everything.json()["total"] == 4


def test_the_series_table_reaches_the_client(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import patch

    from fastapi.testclient import TestClient

    from app import app

    client = TestClient(app)
    _dataset(tmp_path)
    run = SimpleNamespace(run_id="run-1", output_path=str(tmp_path),
                          lesion_type="glioblastoma", queued_requeue_at=None)

    with patch("app.get_pipeline_run", return_value=run), \
         patch("app.get_active_run_by_output_path", return_value=None):
        response = client.get("/api/incomplete-patients/run-1?scope=all")

    rows = {f"{s['patient_id']}/{s['session_id']}": s
            for s in response.json()["sessions"]}
    clean = rows["sub-001/ses-001"]
    assert clean["review_reason"] is None
    assert {s["modality"] for s in clean["all_series"]} == {"t1", "t1c", "t2", "t2fl"}
    assert rows["sub-002/ses-001"]["review_reason"] == "incomplete"
