"""Эндпоинт проверки деперсонализации (ПМИ, таблица 3, шаг 3)."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def _dicom(path: Path, **tags):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()

    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    for name, value in tags.items():
        setattr(ds, name, value)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)
    return path


def _run(tmp_path, input_path=None):
    return SimpleNamespace(run_id="run-1", output_path=str(tmp_path),
                           input_path=str(input_path) if input_path else None)


def _by_name(body, name):
    return next(t for t in body["tags"] if t["name"] == name)


def test_a_clean_tree_reports_no_violations(tmp_path):
    bids = tmp_path / "bids_organized" / "sub-001" / "ses-001" / "anat" / "t1"
    _dicom(bids / "sub-001_ses-001_T1w_0001.dcm",
           PatientID="sub-001", PatientName="sub-001")

    with patch("app.get_pipeline_run", return_value=_run(tmp_path)):
        response = client.get("/api/deidentification/run-1")

    assert response.status_code == 200
    body = response.json()
    assert body["checked"] is True
    assert body["violations_total"] == 0
    assert body["files_checked"] == 1


def test_a_surviving_birth_date_is_reported(tmp_path):
    bids = tmp_path / "bids_organized" / "sub-001" / "ses-001" / "anat" / "t1"
    _dicom(bids / "sub-001_ses-001_T1w_0001.dcm",
           PatientID="sub-001", PatientBirthDate="19611025")

    with patch("app.get_pipeline_run", return_value=_run(tmp_path)):
        response = client.get("/api/deidentification/run-1")

    body = response.json()
    assert body["violations_total"] == 1
    entry = _by_name(body, "PatientBirthDate")
    assert entry["violations"] == 1
    assert entry["example_file"]            # куда смотреть оператору
    assert "19611025" not in response.text  # но не само значение


def test_the_source_column_gives_the_contrast(tmp_path):
    """Шаг 3 таблицы 3 — это сравнение «до» и «после» в одном измерении."""
    source = tmp_path / "input" / "patient" / "series"
    _dicom(source / "orig.dcm", PatientID="HOSP-12345",
           PatientBirthDate="19611025", PatientName="Ivanov")
    bids = tmp_path / "bids_organized" / "sub-001" / "ses-001" / "anat" / "t1"
    _dicom(bids / "sub-001_ses-001_T1w_0001.dcm",
           PatientID="sub-001", PatientName="sub-001")

    with patch("app.get_pipeline_run",
               return_value=_run(tmp_path, input_path=tmp_path / "input")):
        response = client.get("/api/deidentification/run-1")

    body = response.json()
    assert body["source_files_checked"] == 1
    assert _by_name(body, "PatientBirthDate")["source_with_value"] == 1
    assert _by_name(body, "PatientBirthDate")["with_value"] == 0
    assert body["violations_total"] == 0


def test_an_empty_tree_is_not_a_pass(tmp_path):
    (tmp_path / "bids_organized").mkdir(parents=True)

    with patch("app.get_pipeline_run", return_value=_run(tmp_path)):
        response = client.get("/api/deidentification/run-1")

    body = response.json()
    assert body["checked"] is False
    assert body["files_checked"] == 0


def test_the_sampled_mode_marks_itself(tmp_path):
    bids = tmp_path / "bids_organized" / "sub-001" / "ses-001" / "anat" / "t1"
    for i in range(3):
        _dicom(bids / f"f{i}.dcm", PatientID="sub-001")

    with patch("app.get_pipeline_run", return_value=_run(tmp_path)):
        response = client.get("/api/deidentification/run-1?sample=true")

    body = response.json()
    assert body["sampled"] is True
    assert body["files_checked"] == 1


def test_an_unknown_run_is_404():
    with patch("app.get_pipeline_run", return_value=None):
        response = client.get("/api/deidentification/nope")

    assert response.status_code == 404
