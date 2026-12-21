"""Path-based MGMT inference service; numerical inference lives in vendor."""
import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from common.service_base import ServiceBase
from n4_threads import N4_THREADS, itk_threads
from vendor.inference import CHECKPOINT_SHA256, load_model, predict
from vendor.preprocessing import MODALITIES, prepare_roi

ROOT = Path(__file__).resolve().parents[1]
BIDS_SUFFIX = {"T1": "t1", "T1CE": "t1c", "T2": "t2", "FLAIR": "t2fl"}


class MgmtClfService(ServiceBase):
    service_id = "mgmt-clf"
    service_type = "classification"
    manifest_path = str(ROOT / "manifest.yaml")

    def __init__(self, checkpoint: Path | None = None):
        super().__init__()
        self.checkpoint = checkpoint or Path(os.environ.get(
            "MGMT_CHECKPOINT", ROOT / "weights" / self.manifest["model"]["checkpoint"]
        ))
        self.load_error = None

    async def load_model(self):
        self.device = self._inference_device()
        try:
            self.model = load_model(self.checkpoint, self.device)
        except FileNotFoundError:
            self.load_error = "checkpoint_missing"
            raise
        except ValueError:
            self.load_error = "checkpoint_mismatch"
            raise
        except Exception:
            self.load_error = "model_load_failed"
            raise
        self.load_error = None

    def describe_active_model(self):
        return {"load_error": self.load_error} if self.load_error else {}

    def _inference_device(self):
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
            try:
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError("the frozen CUDA inference requires bfloat16")
                # The driver can see GPUs that the pinned wheel cannot run kernels on.
                torch.ones(1, device=device, dtype=torch.bfloat16).add_(1).item()
                return device
            except RuntimeError as exc:
                self.log.warning("MGMT CUDA initialization failed; using unverified CPU inference: %s", exc)
        return torch.device("cpu")

    async def run_inference(self, payload, gpu_id):
        return await asyncio.to_thread(self._predict_case, payload)

    def _predict_case(self, payload):
        if payload.get("lesion_type") != "glioblastoma":
            raise ValueError("MGMT is only supported for glioblastoma")
        case_id = payload.get("case_id")
        if not isinstance(case_id, str) or not case_id or Path(case_id).name != case_id:
            raise ValueError("Expected a BIDS case_id")
        directory = Path(payload["input_dir"])
        images = {
            mod: directory / f"{case_id}_{BIDS_SUFFIX[mod]}.nii.gz" for mod in MODALITIES
        }
        missing = [BIDS_SUFFIX[mod] for mod, path in images.items() if not path.is_file()]
        if missing:
            raise ValueError(f"Missing MGMT modalities: {', '.join(missing)}")
        options = payload.get("options")
        if not isinstance(options, dict):
            raise ValueError("Expected options with brain_mask_path and segmentation_path")
        for key in ("brain_mask_path", "segmentation_path"):
            path = options.get(key)
            if not isinstance(path, str) or not Path(path).is_file():
                raise ValueError(f"Missing or unreadable {key}")
        brain_mask = Path(options["brain_mask_path"]).resolve()
        segmentation = Path(options["segmentation_path"]).resolve()

        with TemporaryDirectory(prefix="mgmt-roi-") as tmp:
            roi_dir = Path(tmp)
            for mod, path in images.items():
                (roi_dir / f"{mod}_brain.nii.gz").symlink_to(path.resolve())
                (roi_dir / f"{mod}_mask.nii.gz").symlink_to(brain_mask)
            # N4 — это 99 % времени расчёта, и вендоренный код зажимает его
            # двумя потоками. Снимаем зажим снаружи; почему это безопасно —
            # в `n4_threads.py`.
            with itk_threads():
                tensor = prepare_roi(roi_dir, segmentation)
        result = predict(self.model, tensor, self.device)
        origin = {key: result.pop(key) for key in ("pipeline_id", "mode", "cohort", "fold")}
        return {
            **result,
            "device": str(self.device),
            "provenance": {
                **self.manifest["provenance"],
                **origin,
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "cuda_equivalence_unverified": self.device.type == "cpu",
                # Часть происхождения, а не настройка скорости: число потоков
                # меняет последний разряд результата (~1e-6 вероятности).
                "n4_threads": N4_THREADS,
                "performance": self.manifest["performance"],
            },
            "deviations": self.manifest["deviations_from_author_pipeline"],
        }


if __name__ == "__main__":
    MgmtClfService().serve(port=5003)
