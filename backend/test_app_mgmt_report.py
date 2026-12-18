import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))
import app as backend
from utils.mgmt_report import brain_mask_path, input_fingerprint


@pytest.fixture
def reports(tmp_path, monkeypatch):
    run = SimpleNamespace(
        lesion_type="glioblastoma", status="completed", output_path=str(tmp_path), config_path=None,
    )
    monkeypatch.setattr(backend, "get_pipeline_run", lambda db, run_id: run if run_id == "known" else None)
    return run


def write_report(run, session="ses-001", *, preprocessed="preprocessed", segmentation="segmentation", **changes):
    root = Path(run.output_path)
    case = f"sub-003_{session}"
    relative = Path("sub-003") / session / "anat"
    path = root / segmentation / relative / "glioblastoma"
    path.mkdir(parents=True, exist_ok=True)
    mask = path / f"{case}_t1c_segmask.nii.gz"
    input_dir = root / preprocessed
    anat = input_dir / relative
    anat.mkdir(parents=True)
    brain_mask = brain_mask_path(input_dir, anat, case)
    brain_mask.parent.mkdir(parents=True)
    modalities = ["t1", "t1c", "t2", "t2fl"]
    for file in [mask, brain_mask, *(anat / f"{case}_{mod}.nii.gz" for mod in modalities)]:
        file.touch()
    report = {
        "patient_id": "sub-003", "session_id": session, "probability_methylated": .73,
        "predicted_label": 1, "threshold": .5, "device": "cpu",
        "provenance": {
            "fold": 2, "cuda_equivalence_unverified": True, "cohort": "combined", "checkpoint_sha256": "a" * 64,
            "performance": {
                "ensemble_five_folds": {"roc_auc": .5384},
                "intended_use": "Research use only. Cannot replace molecular testing.",
                "caveat": "The fold was selected retrospectively.",
            },
        },
        "deviations": ["registration", "brain mask", "tumour segmentation"],
        "input_fingerprint": input_fingerprint(anat, case, modalities, mask, brain_mask),
        **changes,
    }
    (path / f"sub-003_{session}_t1c_mgmt_report.json").write_text(json.dumps(report))
    return report


def test_valid_report_returns_probability_and_full_context(reports):
    valid = write_report(reports)
    write_report(reports, "ses-002", provenance={})
    write_report(reports, "ses-003", patient_id="sub-666")
    response = TestClient(backend.app).get("/api/mgmt-report/known")
    assert response.status_code == 200
    assert response.json() == {"total": 1, "reports": [valid]}


def test_missing_run_absent_report_and_non_gbm_return_not_found(reports):
    client = TestClient(backend.app)
    assert client.get("/api/mgmt-report/missing").status_code == 404
    assert client.get("/api/mgmt-report/known").status_code == 404
    write_report(reports)
    reports.lesion_type = "multiple_sclerosis"
    assert client.get("/api/mgmt-report/known").status_code == 404


def test_active_opted_in_run_marks_response_pending(reports, tmp_path):
    config = tmp_path / "retained.yaml"
    config.write_text("output_structure: {}\n")
    backend.pipeline_manager.pin_mgmt_layout(reports.output_path, "known", config)
    reports.status = "running"
    client = TestClient(backend.app)
    response = client.get("/api/mgmt-report/known")
    assert response.status_code == 202
    assert response.json() == {"total": 0, "reports": []}
    reports.status = "completed"
    assert client.get("/api/mgmt-report/known").status_code == 404


def test_custom_layout_is_preserved_and_stale_results_are_withheld(reports, tmp_path):
    config = tmp_path / "runtime.yaml"
    config.write_text("output_structure: {stage_05_data: aligned, stage_06: masks}\n")
    backend.pipeline_manager.pin_mgmt_layout(reports.output_path, "known", config)
    config.unlink()
    valid = write_report(reports, preprocessed="aligned", segmentation="masks")
    client = TestClient(backend.app)
    assert client.get("/api/mgmt-report/known").json() == {"total": 1, "reports": [valid]}
    (tmp_path / "aligned/sub-003/ses-001/anat/sub-003_ses-001_t2.nii.gz").write_bytes(b"new image")
    assert client.get("/api/mgmt-report/known").status_code == 404


def test_the_layout_is_pinned_for_every_glioblastoma_run(reports, tmp_path):
    """Расчёт по кнопке может случиться через дни, когда рантайм-конфига уже нет.

    Поэтому раскладка каталогов записывается при старте любого прогона
    глиобластомы, а не только когда расчёт заказан заранее: заранее его теперь
    никто не заказывает.
    """
    config = tmp_path / "runtime.yaml"
    config.write_text("output_structure: {stage_05_data: aligned, stage_06: masks}\n")

    backend.pipeline_manager.pin_mgmt_layout(reports.output_path, "known", config)

    assert backend.pipeline_manager.get_mgmt_layout(reports.output_path, "known") == {
        "stage_05_data": "aligned", "stage_06": "masks",
    }
