"""Stage 06 must accept a disease that has one modality and no T1.

The scanner used to demand the four MRI keys and then name the output
from modality_files["t1"]. A chest radiograph has only cxr, and stage 03
names that file with the modality itself: sub-001_ses-001_cxr.nii.gz.
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import yaml

PROJ_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJ_ROOT / "scripts"
sys.path.insert(0, str(PROJ_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

if "aiohttp" not in sys.modules:
    sys.modules["aiohttp"] = MagicMock()

_spec = importlib.util.spec_from_file_location(
    "seg06_cxr", SCRIPTS_DIR / "06_segmentation.py")
seg = importlib.util.module_from_spec(_spec)
sys.modules["seg06_cxr"] = seg
_spec.loader.exec_module(seg)

MRI_MAP = {"t1": "t1", "t1c": "t1c", "t2": "t2", "t2fl": "t2fl"}


def test_cxr_session_is_found_without_an_mri_file(tmp_path):
    anat = tmp_path / "in" / "sub-001" / "ses-001" / "anat"
    anat.mkdir(parents=True)
    (anat / "sub-001_ses-001_cxr.nii.gz").write_bytes(b"not-a-real-nifti")
    seg.args = SimpleNamespace(lesion_type="tuberculosis")

    scanner = seg.BIDSScanner(
        tmp_path / "in",
        tmp_path / "out",
        MRI_MAP,
        required_modalities={"cxr"},
        reference_modality="cxr",
    )
    sessions = scanner.scan()

    assert len(sessions) == 1
    assert set(sessions[0].modality_files) == {"cxr"}
    assert sessions[0].reference_modality == "cxr"
    assert sessions[0].output_mask_path.name == "sub-001_ses-001_cxr_segmask.nii.gz"


def test_mri_session_still_requires_its_four_files(tmp_path):
    anat = tmp_path / "in" / "sub-001" / "ses-001" / "anat"
    anat.mkdir(parents=True)
    for suffix in MRI_MAP.values():
        (anat / f"sub-001_ses-001_{suffix}.nii.gz").write_bytes(b"x")
    seg.args = SimpleNamespace(lesion_type="glioblastoma")

    scanner = seg.BIDSScanner(
        tmp_path / "in", tmp_path / "out", MRI_MAP,
        required_modalities=set(MRI_MAP),
        reference_modality="t1",
    )
    sessions = scanner.scan()

    assert len(sessions) == 1
    assert set(sessions[0].modality_files) == set(MRI_MAP)


def test_modality_map_is_not_required_to_list_mri_keys(tmp_path):
    path = tmp_path / "seg.yaml"
    path.write_text(yaml.dump({
        "segmentation": {"modality_input_map": {"cxr": "cxr"}},
    }), encoding="utf-8")

    assert seg.Config(path).get_modality_map() == {"cxr": "cxr"}
