"""Исследовательский расчёт MGMT: пакетный прогон и запуск на одну сессию.

С 18.12.2026 это не этап пайплайна, а модуль с двумя входами: CLI для
пакетного исследования и бэкенд для одной сессии по кнопке врача. Разница в
обработке ошибок принципиальна и проверяется здесь: пакетный прогон не должен
падать из-за одной сессии, а запуск по кнопке обязан донести ошибку до врача —
молчаливый успех без результата выглядит как работающая функция.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock, Mock, call

import nibabel as nib
import numpy as np
import pytest

from scripts import mgmt_status as stage

ROOT = Path(__file__).resolve().parents[1]


def create_case(root, session, *, empty=False, legacy=False):
    case = f"sub-001_{session}"
    anat = Path("sub-001") / session / "anat"
    masks = root / "segmentation" / anat
    if not legacy:
        masks /= "glioblastoma"
    masks.mkdir(parents=True)
    images = root / "preprocessed" / anat
    images.mkdir(parents=True)
    transforms = root / "transformations" / anat
    transforms.mkdir(parents=True)
    data = np.full((2, 2, 2), 0 if empty else 2, dtype=np.uint8)
    for modality in ("t1", "t1c", "t2", "t2fl"):
        nib.save(nib.Nifti1Image(data, np.eye(4)), images / f"{case}_{modality}.nii.gz")
    tumour = masks / f"{case}_t1c_segmask.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), tumour)
    nib.save(nib.Nifti1Image(data, np.eye(4)), transforms / f"{case}_brain_mask.nii.gz")
    return tumour


def verdict():
    return {
        "probability_methylated": .63, "predicted_label": 1, "threshold": .5, "device": "cuda:0",
        "provenance": {
            "fold": 2, "cuda_equivalence_unverified": False, "checkpoint_sha256": "a" * 64,
            "performance": {
                "ensemble_five_folds": {"roc_auc": .5384},
                "intended_use": "Research use only", "caveat": "Retrospective selection",
            },
        },
        "deviations": ["registration", "brain mask", "tumour segmentation"],
    }


def run(root, predict, *, lesion="glioblastoma", skip_existing=False):
    return stage.process_sessions(
        root / "preprocessed", root / "segmentation", lesion, predict, skip_existing=skip_existing,
    )


@pytest.mark.parametrize("lesion", ["multiple_sclerosis", "tuberculosis"])
def test_other_diseases_are_not_sent(tmp_path, lesion):
    create_case(tmp_path, "ses-001")
    run(tmp_path, lambda _: pytest.fail("other disease sent to MGMT"), lesion=lesion)


def test_empty_mask_is_skipped_and_service_failure_does_not_stop_later_sessions(tmp_path, caplog):
    create_case(tmp_path, "ses-001", empty=True)
    failed = create_case(tmp_path, "ses-002")
    success = create_case(tmp_path, "ses-003", legacy=True)
    session = success.parent.relative_to(tmp_path / "segmentation")
    sent = []

    def predict(payload):
        sent.append(payload["case_id"])
        if payload["case_id"].endswith("ses-002"):
            raise RuntimeError("model not ready")
        assert payload["options"] == {
            "segmentation_path": str(success),
            "brain_mask_path": str(tmp_path / "transformations" / session / "sub-001_ses-003_brain_mask.nii.gz"),
        }
        assert payload["input_dir"] == str(tmp_path / "preprocessed" / session)
        return verdict()

    run(tmp_path, predict)
    assert sent == ["sub-001_ses-002", "sub-001_ses-003"]
    assert "Empty tumor" in caplog.text and "model not ready" in caplog.text
    assert not list(failed.parent.glob("*mgmt_report.json"))
    report, = success.parent.glob("*mgmt_report.json")
    payload = json.loads(report.read_text())
    assert len(payload.pop("input_fingerprint")) == 64
    assert payload == {**verdict(), "patient_id": "sub-001", "session_id": "ses-003"}


def test_an_incomplete_report_is_retried_and_not_written_without_context(tmp_path):
    mask = create_case(tmp_path, "ses-001")
    report = mask.with_name("sub-001_ses-001_t1c_mgmt_report.json")
    report.write_text('{"probability_methylated": 0.63}')
    run(tmp_path, lambda _: {"probability_methylated": .63}, skip_existing=True)
    assert not report.exists()
    run(tmp_path, lambda _: verdict(), skip_existing=True)
    assert json.loads(report.read_text())["provenance"]["fold"] == 2
    run(tmp_path, lambda _: pytest.fail("complete report sent again"), skip_existing=True)


def test_changed_inputs_invalidate_an_existing_report(tmp_path):
    mask = create_case(tmp_path, "ses-001")
    run(tmp_path, lambda _: verdict())
    report, = mask.parent.glob("*mgmt_report.json")
    previous = json.loads(report.read_text())
    image = tmp_path / "preprocessed/sub-001/ses-001/anat/sub-001_ses-001_t2.nii.gz"
    image.touch()
    run(tmp_path, lambda _: {**verdict(), "probability_methylated": .9}, skip_existing=True)
    current = json.loads(report.read_text())
    assert current["input_fingerprint"] != previous["input_fingerprint"]
    assert current["probability_methylated"] == .9
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.uint8), np.eye(4)), mask)
    run(tmp_path, lambda _: pytest.fail("new mask is empty"), skip_existing=True)
    assert not report.exists()


def test_truncated_mask_does_not_abort_later_sessions(tmp_path):
    mask = create_case(tmp_path, "ses-001")
    mask.write_bytes(mask.read_bytes()[:-12])
    valid = create_case(tmp_path, "ses-002")
    run(tmp_path, lambda _: verdict())
    assert not list(mask.parent.glob("*_mgmt_report.json"))
    assert list(valid.parent.glob("*_mgmt_report.json"))


def test_service_client_polls_the_shared_job_contract():
    client = Mock()
    bodies = [{"job_id": "mgmt-job"}, {"status": "succeeded"}, verdict()]
    client.request.side_effect = [Mock(status_code=200, json=Mock(return_value=body)) for body in bodies]
    payload = {"case_id": "sub-001_ses-001"}
    url = "http://service-mgmt-clf:5003"
    assert stage.request_prediction(client, url, payload) == verdict()
    assert client.request.call_args_list == [
        call("POST", f"{url}/predict", json=payload, timeout=30),
        call("GET", f"{url}/predict/mgmt-job/status", timeout=30),
        call("GET", f"{url}/predict/mgmt-job/result", timeout=30),
    ]


def fake_client(result=None, *, manifest=True):
    """Stand-in for requests.Session: the manifest, then the async job contract."""
    client = MagicMock()
    client.__enter__.return_value = client
    client.get.return_value = (
        Mock(status_code=200, json=Mock(return_value={"model": {"checkpoint_sha256": "a" * 64}}))
        if manifest else Mock(status_code=503, raise_for_status=Mock(side_effect=RuntimeError("down")))
    )
    client.request.side_effect = [
        Mock(status_code=200, json=Mock(return_value={"job_id": "mgmt-job"})),
        Mock(status_code=200, json=Mock(return_value={"status": "succeeded"})),
        Mock(status_code=200, json=Mock(return_value=result if result is not None else verdict())),
    ]
    return client


@pytest.fixture
def service(monkeypatch):
    """Registry and HTTP client replaced; everything below them stays real."""
    monkeypatch.setattr(stage, "resolve_service_url", lambda override=None: "http://service-mgmt-clf:5003")

    def install(client):
        monkeypatch.setattr(stage.requests, "Session", lambda: client)
        return client

    return install


def test_run_sessions_computes_only_the_requested_session(tmp_path, service):
    """Кнопка относится к одному снимку: соседние сессии трогать нельзя."""
    create_case(tmp_path, "ses-001")
    wanted = create_case(tmp_path, "ses-002")
    client = service(fake_client())

    stage.run_sessions(tmp_path / "preprocessed", tmp_path / "segmentation",
                       only_case="sub-001_ses-002", strict=True)

    assert client.request.call_args_list[0] == call(
        "POST", "http://service-mgmt-clf:5003/predict",
        json={
            "case_id": "sub-001_ses-002", "lesion_type": "glioblastoma",
            "input_dir": str(tmp_path / "preprocessed/sub-001/ses-002/anat"),
            "output_dir": str(wanted.parent),
            "options": {
                "segmentation_path": str(wanted),
                "brain_mask_path": str(tmp_path / "transformations/sub-001/ses-002/anat"
                                       "/sub-001_ses-002_brain_mask.nii.gz"),
            },
        },
        timeout=30,
    )
    assert list(wanted.parent.glob("*_mgmt_report.json"))
    assert not list((tmp_path / "segmentation/sub-001/ses-001").rglob("*_mgmt_report.json"))


def test_run_sessions_refuses_a_session_it_cannot_find(tmp_path, service):
    """Опечатка в сессии не должна выглядеть как успешный расчёт без отчёта."""
    create_case(tmp_path, "ses-001")
    service(fake_client())

    with pytest.raises(ValueError, match="sub-001_ses-009"):
        stage.run_sessions(tmp_path / "preprocessed", tmp_path / "segmentation",
                           only_case="sub-001_ses-009", strict=True)


def test_strict_mode_raises_the_reason_instead_of_logging_it(tmp_path, service):
    """Нет маски — врач обязан это прочитать, а не ждать пустоты."""
    create_case(tmp_path, "ses-001", empty=True)
    service(fake_client())

    with pytest.raises(ValueError, match="Empty tumor"):
        stage.run_sessions(tmp_path / "preprocessed", tmp_path / "segmentation",
                           only_case="sub-001_ses-001", strict=True)


def test_an_unreachable_service_is_raised_for_a_single_session(tmp_path, service):
    """Выключенный сервис — это сообщение врачу, а не строка в логе бэкенда."""
    create_case(tmp_path, "ses-001")
    service(fake_client(manifest=False))

    with pytest.raises(RuntimeError):
        stage.run_sessions(tmp_path / "preprocessed", tmp_path / "segmentation",
                           only_case="sub-001_ses-001", strict=True)


def test_a_batch_run_survives_an_unverifiable_manifest(tmp_path, service):
    """Пакетное исследование не должно останавливаться из-за сверки манифеста."""
    mask = create_case(tmp_path, "ses-001")
    service(fake_client(manifest=False))

    stage.run_sessions(tmp_path / "preprocessed", tmp_path / "segmentation", skip_existing=False)

    assert list(mask.parent.glob("*_mgmt_report.json"))


def test_resolve_service_url_prefers_the_override_over_the_registry():
    assert stage.resolve_service_url("http://localhost:5003/") == "http://localhost:5003"
    assert stage.resolve_service_url() == "http://service-mgmt-clf:5003"


def test_resolve_service_url_refuses_a_service_turned_off_in_the_registry(monkeypatch, tmp_path):
    registry = tmp_path / "services.yaml"
    registry.write_text("analysis_services:\n  mgmt:\n    url: http://x\n    enabled: false\n")
    monkeypatch.setattr(stage, "SERVICE_REGISTRY", registry)

    with pytest.raises(RuntimeError, match="disabled"):
        stage.resolve_service_url()
