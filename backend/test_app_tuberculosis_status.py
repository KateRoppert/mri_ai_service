"""Статус прогона туберкулёза отдаёт три глобальных этапа и вердикт из файла.

Семь строк StageExecution в базе остаются. В ответе их меньше, потому что
этапы 04, 05, 07 и 08 к этому типу не относятся. Вердикт не лежит в столбце:
его читают из classification.json на каждый запрос.
"""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))

from app import app
from database import SessionLocal, StageExecution, create_pipeline_run

@pytest.fixture
def client():
    return TestClient(app)


def _run(tmp_path, lesion_type):
    output = tmp_path / lesion_type
    output.mkdir()
    db = SessionLocal()
    try:
        run = create_pipeline_run(
            db, str(tmp_path / "in"), str(output), lesion_type=lesion_type)
        return run.run_id, output
    finally:
        db.close()


def _forget(run_id):
    db = SessionLocal()
    try:
        db.query(StageExecution).filter(StageExecution.run_id == run_id).delete()
        from database import PipelineRun
        db.query(PipelineRun).filter(PipelineRun.run_id == run_id).delete()
        db.commit()
    finally:
        db.close()


@pytest.fixture
def tb_run(tmp_path):
    run_id, _output = _run(tmp_path, "tuberculosis")
    try:
        yield run_id
    finally:
        _forget(run_id)


@pytest.fixture
def tb_run_with_verdict(tmp_path):
    run_id, output = _run(tmp_path, "tuberculosis")
    verdict = (output / "segmentation" / "sub-001" / "ses-001" / "anat" /
               "tuberculosis" / "sub-001_ses-001_classification.json")
    verdict.parent.mkdir(parents=True)
    verdict.write_text(json.dumps({
        "label": "tuberculosis",
        "probability": 0.935,
        "threshold": 0.5,
        "encoder": "microsoft/rad-dino",
        "head": "head_shenzhen_montgomery.pkl",
        "source_file": "sub-001_ses-001_cxr.nii.gz",
    }), encoding="utf-8")
    try:
        yield run_id
    finally:
        _forget(run_id)


@pytest.fixture
def gbm_run(tmp_path):
    run_id, _output = _run(tmp_path, "glioblastoma")
    try:
        yield run_id
    finally:
        _forget(run_id)


def test_status_lists_only_the_applicable_stages(client, tb_run):
    numbers = [s["stage_number"] for s in client.get(
        f"/api/pipeline/status/{tb_run}").json()["stages"]]
    assert numbers == [1, 2, 5]


def test_status_carries_the_verdict(client, tb_run_with_verdict):
    body = client.get(f"/api/pipeline/status/{tb_run_with_verdict}").json()
    assert body["classification"]["label"] == "tuberculosis"
    assert body["classification"]["probability"] == 0.935


def test_verdict_is_null_before_the_run_finishes(client, tb_run):
    assert client.get(f"/api/pipeline/status/{tb_run}").json()["classification"] is None


def test_viewer_lists_the_radiograph_without_a_mask(client, tmp_path):
    output = tmp_path / "out"
    image = (output / "nifti" / "sub-001" / "ses-001" / "anat" /
             "sub-001_ses-001_cxr.nii.gz")
    image.parent.mkdir(parents=True)
    image.write_bytes(b"nii")
    db = SessionLocal()
    run = create_pipeline_run(
        db, str(tmp_path / "in"), str(output), lesion_type="tuberculosis")
    run.current_stage = 5
    db.commit()
    run_id = run.run_id
    db.close()
    try:
        body = client.get(f"/api/nifti-files/{run_id}").json()
        assert body["total"] == 1
        assert body["files"][0]["filename"] == "sub-001_ses-001_cxr.nii.gz"
        assert body["files"][0]["modality"] == "CXR"
        assert body["files"][0]["mask_url"] == ""
    finally:
        _forget(run_id)


def test_mri_status_shape_is_unchanged(client, gbm_run):
    numbers = [s["stage_number"] for s in client.get(
        f"/api/pipeline/status/{gbm_run}").json()["stages"]]
    assert numbers == [1, 2, 3, 4, 5, 6, 7]
