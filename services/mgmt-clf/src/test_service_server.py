import asyncio
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (0, 1, 2)]

torch = pytest.importorskip("torch")
pytest.importorskip("quart")
import service_server
from service_server import MgmtClfService
from vendor.preprocessing import MODALITIES, TARGET


@pytest.fixture
def case(tmp_path):
    anat = tmp_path / "sub-001" / "ses-001" / "anat"
    anat.mkdir(parents=True)
    for suffix in ("t1", "t1c", "t2", "t2fl", "mask", "tumour"):
        nib.save(nib.Nifti1Image(np.zeros((3, 3, 3), dtype=np.uint8), np.eye(4)),
                 anat / f"sub-001_ses-001_{suffix}.nii.gz")
    return {
        "case_id": "sub-001_ses-001", "lesion_type": "glioblastoma",
        "input_dir": str(anat), "output_dir": str(tmp_path),
        "options": {
            "segmentation_path": str(anat / "sub-001_ses-001_tumour.nii.gz"),
            "brain_mask_path": str(anat / "sub-001_ses-001_mask.nii.gz"),
        },
    }


@pytest.mark.parametrize("wrong_hash", [False, True])
@pytest.mark.asyncio
async def test_bad_checkpoint_keeps_health_loading(tmp_path, monkeypatch, caplog, wrong_hash):
    checkpoint = tmp_path / "best_auc.ckpt"
    if wrong_hash:
        checkpoint.write_bytes(b"not the frozen fold")
    service = MgmtClfService(checkpoint)
    monkeypatch.setattr(service, "_install_signal_probe", lambda: None)
    async with service.app.test_app() as app:
        client = app.test_client()
        health = await (await client.get("/health")).get_json()
        assert health["status"] == "loading"
        assert health["active_model"]["load_error"] == (
            "checkpoint_mismatch" if wrong_hash else "checkpoint_missing"
        )
        assert (await client.post("/predict", json={})).status_code == 503
    assert ("does not match" if wrong_hash else "FileNotFoundError") in caplog.text


@pytest.mark.asyncio
async def test_missing_modality_is_reported(case):
    (Path(case["input_dir"]) / "sub-001_ses-001_t2fl.nii.gz").unlink()
    with pytest.raises(ValueError, match="Missing.*t2fl"):
        await MgmtClfService().run_inference(case, 0)


@pytest.mark.asyncio
async def test_cuda_without_kernels_falls_back_to_cpu(monkeypatch, caplog):
    service = MgmtClfService()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    def unsupported(*args, **kwargs):
        raise RuntimeError("no kernel image is available for execution on the device")

    monkeypatch.setattr(torch, "ones", unsupported)
    monkeypatch.setattr(service_server, "load_model", lambda checkpoint, device: device)
    await service.load_model()
    assert service.model.type == service.device.type == "cpu"
    assert "CPU" in caplog.text


@pytest.mark.asyncio
async def test_wrong_grid_is_a_failed_job_not_an_http_500(case, monkeypatch):
    service = MgmtClfService()
    async def ready():
        return None
    monkeypatch.setattr(service, "load_model", ready)
    monkeypatch.setattr(service, "_install_signal_probe", lambda: None)
    async with service.app.test_app() as app:
        client = app.test_client()
        reply = await client.post("/predict", json=case)
        assert reply.status_code == 202
        job_id = (await reply.get_json())["job_id"]
        async with asyncio.timeout(5):
            while True:
                status = await client.get(f"/predict/{job_id}/status")
                body = await status.get_json()
                if body["status"] == "failed":
                    break
                await asyncio.sleep(.01)
        assert "frozen FSL MNI152" in body["error"]
        assert (await client.get(f"/predict/{job_id}/result")).status_code == 409


@pytest.mark.asyncio
async def test_author_input_mapping_and_research_context(case, monkeypatch):
    service = MgmtClfService()
    service.model = lambda tensor: torch.zeros((1, 1), device=tensor.device)
    service.device = torch.device("cpu")

    def roi(directory, segmentation):
        assert segmentation == Path(case["options"]["segmentation_path"])
        for author, bids in {"T1": "t1", "T1CE": "t1c", "T2": "t2", "FLAIR": "t2fl"}.items():
            assert (directory / f"{author}_brain.nii.gz").resolve() == (
                Path(case["input_dir"]) / f"sub-001_ses-001_{bids}.nii.gz")
            assert (directory / f"{author}_mask.nii.gz").resolve() == Path(case["options"]["brain_mask_path"])
        return np.zeros((len(MODALITIES), *TARGET), dtype=np.float32)

    monkeypatch.setattr(service_server, "prepare_roi", roi)
    report = await service.run_inference(case, 0)
    assert report["probability_methylated"] == report["threshold"] == .5
    assert report["predicted_label"] == 1
    assert report["device"] == "cpu"
    assert report["provenance"]["cuda_equivalence_unverified"] is True
    assert report["provenance"]["fold"] == 2
    assert report["provenance"]["performance"]["ensemble_five_folds"]["roc_auc"] == .5384
    assert "cannot replace molecular testing" in report["provenance"]["performance"]["intended_use"]
    assert [item.split(":")[0] for item in report["deviations"]] == [
        "registration", "brain mask", "tumour segmentation",
    ]


@pytest.mark.asyncio
async def test_the_report_records_how_many_threads_n4_used(case, monkeypatch):
    """Число потоков меняет последний разряд результата — значит, это часть
    происхождения, а не настройка производительности."""
    service = MgmtClfService()
    service.model = lambda tensor: torch.zeros((1, 1), device=tensor.device)
    service.device = torch.device("cpu")
    monkeypatch.setattr(service_server, "prepare_roi",
                        lambda *_: np.zeros((len(MODALITIES), *TARGET), dtype=np.float32))

    report = await service.run_inference(case, 0)

    assert report["provenance"]["n4_threads"] == service_server.N4_THREADS
