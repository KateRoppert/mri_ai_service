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
    assert response.json() == {"total": 1, "reports": [valid], "jobs": {}}


def test_an_unknown_or_non_gbm_run_is_not_found_but_an_empty_one_is_normal(reports):
    """Отсутствие отчёта перестало быть ошибкой: его считают по кнопке."""
    client = TestClient(backend.app)
    assert client.get("/api/mgmt-report/missing").status_code == 404
    empty = client.get("/api/mgmt-report/known")
    assert empty.status_code == 200
    assert empty.json() == {"total": 0, "reports": [], "jobs": {}}
    write_report(reports)
    reports.lesion_type = "multiple_sclerosis"
    assert client.get("/api/mgmt-report/known").status_code == 404


def test_custom_layout_is_preserved_and_stale_results_are_withheld(reports, tmp_path):
    config = tmp_path / "runtime.yaml"
    config.write_text("output_structure: {stage_05_data: aligned, stage_06: masks}\n")
    backend.pipeline_manager.pin_mgmt_layout(reports.output_path, "known", config)
    config.unlink()
    valid = write_report(reports, preprocessed="aligned", segmentation="masks")
    client = TestClient(backend.app)
    assert client.get("/api/mgmt-report/known").json() == {"total": 1, "reports": [valid], "jobs": {}}
    (tmp_path / "aligned/sub-003/ses-001/anat/sub-003_ses-001_t2.nii.gz").write_bytes(b"new image")
    stale = client.get("/api/mgmt-report/known")
    assert stale.status_code == 200 and stale.json()["reports"] == []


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


@pytest.fixture
def jobs(monkeypatch):
    """Свежий реестр задач на каждый тест: состояние процессное, не запросное."""
    from mgmt_jobs import MgmtJobs
    registry = MgmtJobs()
    monkeypatch.setattr(backend, "mgmt_jobs", registry)
    return registry


@pytest.fixture
def inference(monkeypatch):
    """Перехват расчёта: тесты эндпоинта не ходят в сервис модели."""
    calls = []

    def fake(input_dir, output_dir, **options):
        calls.append({"input_dir": input_dir, "output_dir": output_dir, **options})
        hook = options.pop("_", None) or getattr(fake, "effect", None)
        if hook:
            hook()

    fake.calls = calls
    monkeypatch.setattr(backend, "run_mgmt_sessions", fake)
    return fake


def pin(run, tmp_path, **structure):
    config = tmp_path / "runtime.yaml"
    config.write_text(json.dumps({"output_structure": structure}))
    backend.pipeline_manager.pin_mgmt_layout(run.output_path, "known", config)


def settled(registry, timeout=2.0):
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        states = registry.states("known")
        if not any(state.state == "running" for state in states.values()):
            return states
        time.sleep(0.01)
    raise AssertionError("задача не завершилась")


def test_post_computes_one_session_and_answers_running(reports, tmp_path, jobs, inference):
    """Кнопка относится к выбранному снимку, значит и расчёт — к одной сессии."""
    pin(reports, tmp_path, stage_05_data="preprocessed", stage_06="segmentation")

    response = TestClient(backend.app).post("/api/mgmt-report/known/sub-003/ses-001")

    assert response.status_code == 202
    assert response.json() == {"state": "running", "report": None}
    settled(jobs)
    assert inference.calls == [{
        "input_dir": tmp_path / "preprocessed", "output_dir": tmp_path / "segmentation",
        "only_case": "sub-003_ses-001", "skip_existing": True, "strict": True,
    }]


def test_post_returns_an_existing_report_without_recomputing(reports, tmp_path, jobs, inference):
    pin(reports, tmp_path, stage_05_data="preprocessed", stage_06="segmentation")
    valid = write_report(reports)

    response = TestClient(backend.app).post("/api/mgmt-report/known/sub-003/ses-001")

    assert response.status_code == 200
    assert response.json() == {"state": "done", "report": valid}
    assert inference.calls == []


def test_a_run_without_a_pinned_layout_falls_back_to_the_default_directories(
        reports, tmp_path, jobs, inference):
    """Прогоны до 18.12.2026 раскладку не записывали.

    Догадка безопасна именно потому, что неверная догадка громкая: расчёт
    тогда сообщит, что сессии нет, и назовёт каталог, где искал.
    """
    response = TestClient(backend.app).post("/api/mgmt-report/known/sub-003/ses-001")

    assert response.status_code == 202
    settled(jobs)
    assert inference.calls == [{
        "input_dir": tmp_path / "preprocessed", "output_dir": tmp_path / "segmentation",
        "only_case": "sub-003_ses-001", "skip_existing": True, "strict": True,
    }]


def test_post_is_refused_for_a_run_or_identifier_it_cannot_serve(reports, tmp_path, jobs, inference):
    pin(reports, tmp_path, stage_05_data="preprocessed", stage_06="segmentation")
    client = TestClient(backend.app)

    assert client.post("/api/mgmt-report/missing/sub-003/ses-001").status_code == 404
    assert client.post("/api/mgmt-report/known/../../etc/ses-001").status_code in (404, 405)
    assert client.post("/api/mgmt-report/known/sub-003/anat").status_code == 404
    reports.lesion_type = "multiple_sclerosis"
    assert client.post("/api/mgmt-report/known/sub-003/ses-001").status_code == 404
    assert inference.calls == []


def test_a_running_job_makes_the_listing_pending(reports, tmp_path, jobs, inference):
    import threading
    release = threading.Event()
    inference.effect = lambda: release.wait(2)
    pin(reports, tmp_path, stage_05_data="preprocessed", stage_06="segmentation")
    client = TestClient(backend.app)
    client.post("/api/mgmt-report/known/sub-003/ses-001")

    response = client.get("/api/mgmt-report/known")

    assert response.status_code == 202
    assert response.json() == {
        "total": 0, "reports": [], "jobs": {"sub-003/ses-001": {"state": "running", "error": None}},
    }
    release.set()
    settled(jobs)


def test_a_failed_job_reaches_the_doctor_through_the_listing(reports, tmp_path, jobs, inference):
    """Иначе причина осталась бы в логе бэкенда, а кнопка — в вечной загрузке."""
    def explode():
        raise ValueError("Missing atlas-space tumour segmentation")

    inference.effect = explode
    pin(reports, tmp_path, stage_05_data="preprocessed", stage_06="segmentation")
    client = TestClient(backend.app)
    client.post("/api/mgmt-report/known/sub-003/ses-001")
    settled(jobs)

    response = client.get("/api/mgmt-report/known")

    assert response.status_code == 200
    assert response.json()["jobs"] == {
        "sub-003/ses-001": {"state": "failed", "error": "Missing atlas-space tumour segmentation"},
    }
