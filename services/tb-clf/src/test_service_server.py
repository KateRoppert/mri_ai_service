"""Контракт сервиса классификации туберкулёза: вердикт без маски.

Энкодер подменяется: тест не грузит RAD-DINO и не открывает веса головы.
Порог читается из манифеста, а не зашит в ответ.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "services"))
sys.path.insert(0, str(REPO / "services" / "tb-clf" / "src"))

from service_server import TbClfService  # noqa: E402


_FAKE = {"probability": 0.93}


class _Head:
    def predict_proba(self, vector):
        probability = _FAKE["probability"]
        return np.array([[1.0 - probability, probability]])


@pytest.fixture
def fake_encoder(monkeypatch):
    async def _load(self):
        self._head = _Head()
        self._model_ready = True

    monkeypatch.setattr(TbClfService, "load_model", _load)
    monkeypatch.setattr(TbClfService, "_embed", lambda self, image: np.zeros(8))


@pytest.fixture
def manifest_threshold_07(tmp_path, monkeypatch):
    data = yaml.safe_load((REPO / "services" / "tb-clf" / "manifest.yaml").read_text())
    data["capabilities"]["output"]["threshold"] = 0.7
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(data))
    monkeypatch.setattr(TbClfService, "manifest_path", str(path))


def _write_nifti(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "sub-001_ses-001_cxr.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((8, 8), dtype=np.float32), np.eye(4)), path)
    return path


def _payload(probability=0.93):
    _FAKE["probability"] = probability
    directory = Path(tempfile.mkdtemp())
    _write_nifti(directory)
    return {
        "case_id": "sub-001_ses-001",
        "input_dir": str(directory),
        "output_dir": str(directory),
        "lesion_type": "tuberculosis",
    }


def test_manifest_declares_classification_output():
    manifest = yaml.safe_load((REPO / "services" / "tb-clf" / "manifest.yaml").read_text())
    assert manifest["capabilities"]["lesion_types"] == ["tuberculosis"]
    assert manifest["capabilities"]["output"]["kind"] == "binary_classification"
    assert manifest["capabilities"]["output"]["threshold"] == 0.5
    assert manifest["resources"]["needs_gpu"] is False


@pytest.mark.asyncio
async def test_inference_returns_a_verdict_without_a_mask(tmp_path, fake_encoder):
    _write_nifti(tmp_path)
    _FAKE["probability"] = 0.93
    result = await TbClfService().run_inference(
        {"case_id": "sub-001_ses-001", "input_dir": str(tmp_path),
         "output_dir": str(tmp_path), "lesion_type": "tuberculosis"}, gpu_id=0)
    assert "mask_path" not in result
    assert result["classification"]["label"] in ("tuberculosis", "normal")
    assert 0.0 <= result["classification"]["probability"] <= 1.0
    assert result["classification"]["threshold"] == 0.5
    assert result["classification"]["source_file"].endswith(".nii.gz")


@pytest.mark.asyncio
async def test_threshold_comes_from_the_manifest(fake_encoder, manifest_threshold_07):
    result = await TbClfService().run_inference(_payload(probability=0.6), gpu_id=0)
    assert result["classification"]["label"] == "normal"
