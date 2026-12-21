from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.amp import autocast

from .model import build_model

CHECKPOINT_SHA256 = "1e282a23bcc3575120a00974ac23fa0b1daef1b459e14e34ae0ba613bbe3ff71"
CUDA_AUTOCAST_DTYPE = torch.bfloat16


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def load_model(checkpoint: Path, device: torch.device):
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if sha256_file(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint does not match D0_WI5_NY0/roi/combined/fold_2")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model().to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model


@torch.inference_mode()
def predict(model, x: np.ndarray, device: torch.device) -> dict:
    if x.shape != (4, 96, 96, 96) or not np.isfinite(x).all():
        raise ValueError("Expected a finite 4 x 96 x 96 x 96 tensor")
    tensor = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    tensor = tensor.unsqueeze(0).to(device)
    with autocast("cuda", enabled=device.type == "cuda", dtype=CUDA_AUTOCAST_DTYPE):
        z = model(tensor)
    if not torch.isfinite(z).all() or z.numel() != 1:
        raise RuntimeError("Invalid model output")
    logits = z.float().cpu().numpy().reshape(-1)
    probability = float((1 / (1 + np.exp(-logits)))[0])
    return {
        "probability_methylated": probability,
        "predicted_label": int(probability >= 0.5),
        "threshold": 0.5,
        "pipeline_id": "D0_WI5_NY0",
        "mode": "roi",
        "cohort": "combined",
        "fold": 2,
    }
