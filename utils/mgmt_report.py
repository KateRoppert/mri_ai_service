"""The on-disk and API contract: a probability is never valid on its own."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Probability = Annotated[float, Field(ge=0, le=1, strict=True)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
STAGE_KEY = "stage_09_mgmt_status"
MASK_SUFFIX = "_segmask.nii.gz"
REPORT_SUFFIX = "_mgmt_report.json"


def write_json_atomic(path: Path, text: str) -> None:
    with NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            tmp.write(text)
            tmp.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def brain_mask_path(input_dir: Path, anat: Path, case: str) -> Path:
    # Stage 05 writes its masks here in both skull-stripping modes.
    return input_dir.parent / "transformations" / anat.relative_to(input_dir) / f"{case}_brain_mask.nii.gz"


def input_fingerprint(anat: Path, case: str, modalities: list[str], mask: Path, brain_mask: Path) -> str:
    """Detect rewritten/replaced inputs without re-reading MRI pixels on every API call."""
    paths = [mask, brain_mask, *(anat / f"{case}_{mod}.nii.gz" for mod in sorted(modalities))]
    stats = []
    for path in paths:
        info = path.stat()
        stats.append((path.name, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return hashlib.sha256(json.dumps(stats).encode("utf-8")).hexdigest()


class EnsemblePerformance(BaseModel):
    model_config = ConfigDict(extra="allow")
    roc_auc: Probability


class MgmtPerformance(BaseModel):
    model_config = ConfigDict(extra="allow")
    ensemble_five_folds: EnsemblePerformance
    intended_use: Text
    caveat: Text


class MgmtProvenance(BaseModel):
    model_config = ConfigDict(extra="allow")
    fold: Annotated[int, Field(ge=1, le=5, strict=True)]
    checkpoint_sha256: Sha256
    cuda_equivalence_unverified: bool
    performance: MgmtPerformance


class MgmtReport(BaseModel):
    patient_id: Annotated[str, StringConstraints(pattern=r"^sub-\d+$")]
    session_id: Annotated[str, StringConstraints(pattern=r"^ses-\d+$")]
    probability_methylated: Probability
    predicted_label: Literal[0, 1]
    threshold: Probability
    device: Text
    provenance: MgmtProvenance
    deviations: Annotated[list[Text], Field(min_length=3)]
    input_fingerprint: Sha256

    @model_validator(mode="after")
    def check_label_and_device(self):
        if self.predicted_label != int(self.probability_methylated >= self.threshold):
            raise ValueError("MGMT label does not match probability and threshold")
        if self.device == "cpu" and not self.provenance.cuda_equivalence_unverified:
            raise ValueError("CPU results must be marked unverified against CUDA")
        return self
