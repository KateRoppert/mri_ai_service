#!/usr/bin/env python3
"""Сервис классификации туберкулёза по рентгенограмме.

Наследник ServiceBase: тот же контракт POST /predict, но результат —
вердикт, а не маска. Порог берётся из манифеста. Веса только читаются
с примонтированного каталога, при старте ничего не скачивается.
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.service_base import ServiceBase
from dicom_image import nifti_to_pil


def _weights_dir() -> Path:
    """Каталог весов: явный путь, том контейнера или соседний weights/."""
    override = os.environ.get("TB_CLF_WEIGHTS")
    if override:
        return Path(override)
    mounted = Path("/app/weights")
    if (mounted / "head_shenzhen_montgomery.pkl").is_file():
        return mounted
    return Path(__file__).resolve().parents[1] / "weights"


class TbClfService(ServiceBase):
    service_id = "tb-clf"
    service_type = "classification"
    manifest_path = str(Path(__file__).resolve().parents[1] / "manifest.yaml")

    def _output(self) -> dict[str, Any]:
        return (self.manifest.get("capabilities") or {}).get("output") or {}

    def _model_block(self) -> dict[str, Any]:
        return self.manifest.get("model") or {}

    def _encoder_id(self) -> str:
        return str(self._model_block().get("encoder") or "microsoft/rad-dino")

    def _head_name(self) -> str:
        return str(self._model_block().get("head") or "head_shenzhen_montgomery.pkl")

    def _threshold(self) -> float:
        value = self._output().get("threshold")
        if value is None:
            return 0.5
        return float(value)

    async def load_model(self) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        weights = _weights_dir()
        if (weights / "hub").is_dir():
            os.environ.setdefault("HF_HOME", str(weights))

        import torch
        from transformers import AutoImageProcessor, AutoModel

        encoder_id = self._encoder_id()
        self._processor = AutoImageProcessor.from_pretrained(encoder_id)
        self._encoder = AutoModel.from_pretrained(encoder_id)
        self._encoder.eval()
        self._torch = torch
        # The head is a LogisticRegression we trained and shipped ourselves
        # (weights/head_shenzhen_montgomery.pkl, read-only mount). It is not
        # user input; pickle is how scikit-learn persists that estimator.
        with open(weights / self._head_name(), "rb") as handle:
            self._head = pickle.load(handle)

    def _find_source(self, input_dir: Path, case_id: str) -> Path:
        radiographs = [
            path for path in input_dir.rglob("*.nii.gz")
            if case_id in path.name and "cxr" in path.name.lower()
        ]
        if not radiographs:
            radiographs = [
                path for path in input_dir.rglob("*.nii.gz") if case_id in path.name
            ]
        if not radiographs:
            raise FileNotFoundError(
                f"no radiograph for {case_id} in {input_dir}"
            )
        return sorted(radiographs)[0]

    def _embed(self, image: Image.Image) -> np.ndarray:
        torch = self._torch
        with torch.no_grad():
            inputs = self._processor(images=image, return_tensors="pt")
            vector = self._encoder(**inputs).pooler_output[0].numpy()
        return np.asarray(vector)

    def _probability(self, image: Image.Image) -> float:
        vector = self._embed(image).reshape(1, -1)
        return float(self._head.predict_proba(vector)[0, 1])

    async def run_inference(self, payload: dict[str, Any], gpu_id: int) -> dict[str, Any]:
        if getattr(self, "_head", None) is None:
            await self.load_model()

        case_id = str(payload["case_id"])
        source = self._find_source(Path(payload["input_dir"]), case_id)
        probability = self._probability(nifti_to_pil(source))
        threshold = self._threshold()
        label = "tuberculosis" if probability >= threshold else "normal"
        return {
            "classification": {
                "label": label,
                "probability": probability,
                "threshold": threshold,
                "encoder": self._encoder_id(),
                "head": self._head_name(),
                "source_file": str(source),
            }
        }


if __name__ == "__main__":
    TbClfService().serve(host="0.0.0.0", port=5002)
