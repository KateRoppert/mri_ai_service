"""Chest radiographs have an empty SeriesDescription.

MRI text heuristics and the TR/TE fallback must not run for a disease that
declares `dicom_modality_map`: the DICOM Modality tag is the only source,
and a tag the map does not name stays unrecognized rather than becoming cxr.
"""
import importlib.util
import logging
import os
import subprocess
import sys
from pathlib import Path

import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import (
    CTImageStorage,
    ComputedRadiographyImageStorage,
    ExplicitVRLittleEndian,
    MRImageStorage,
    generate_uid,
)

PROJ_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJ_ROOT / "scripts"
sys.path.insert(0, str(PROJ_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

_spec = importlib.util.spec_from_file_location(
    "reorg01_cxr", SCRIPTS_DIR / "01_reorganize_folders.py")
reorg = importlib.util.module_from_spec(_spec)
sys.modules["reorg01_cxr"] = reorg
_spec.loader.exec_module(reorg)

from utils.config_loader import load_series_scoring_config

_SOP = {
    "CR": ComputedRadiographyImageStorage,
    "DX": ComputedRadiographyImageStorage,
    "CT": CTImageStorage,
    "MR": MRImageStorage,
}


def _write_dicom(directory: Path, modality: str, series_description: str,
                 study_date: str = "20200101") -> Path:
    """One header-only DICOM, enough for detect_modality and the date fallback."""
    directory.mkdir(parents=True, exist_ok=True)
    sop = _SOP[modality]
    ds = Dataset()
    ds.Modality = modality
    ds.SeriesDescription = series_description
    ds.ProtocolName = ""
    ds.StudyDate = study_date
    ds.SOPClassUID = sop
    ds.SOPInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.PatientID = "P68571"
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = sop
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    path = directory / "0001.dcm"
    pydicom.dcmwrite(path, ds, enforce_file_format=True)
    return directory


def _checker(lesion_type: str):
    return reorg.ModalityDetector(
        logging.getLogger("test_reorganize_cxr"),
        scoring_config=load_series_scoring_config(),
        lesion_type=lesion_type,
    )


def _organize(patient_dir: Path, lesion_type: str):
    """Run one patient through the real stage-01 entry and return its session."""
    output = patient_dir.parent / "bids_out"
    result = reorg.process_single_patient(
        patient_dir=patient_dir,
        input_dir=patient_dir.parent,
        output_dir=output,
        patient_mapping={patient_dir.name: "sub-001"},
        lesion_type=lesion_type,
        include_incomplete=True,
        log_level=logging.WARNING,
    )
    assert result["status"] == "ok", result["reason"]
    return next(iter(result["data"]["sessions"].values()))


def test_stage01_lists_tuberculosis_as_a_lesion_type():
    """A closed choices list rejected the disease before any DICOM was read."""
    env = dict(**os.environ, PYTHONPATH=str(PROJ_ROOT))
    result = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "01_reorganize_folders.py"), "--help"],
        capture_output=True, text=True, check=False, env=env,
    )
    assert result.returncode == 0
    assert "tuberculosis" in result.stdout


def test_cr_series_without_description_becomes_cxr(tmp_path):
    """Empty SeriesDescription must not hide a CR series: the tag says CR."""
    series = _write_dicom(tmp_path, modality="CR", series_description="")
    modality, _desc, _info = _checker("tuberculosis").detect_modality(series)
    assert modality == "cxr"


def test_unmapped_modality_is_not_guessed(tmp_path):
    """CT under tuberculosis is not a chest radiograph, even if the text looks like T1."""
    series = _write_dicom(
        tmp_path, modality="CT", series_description="ax t1 mprage")
    modality, _desc, _info = _checker("tuberculosis").detect_modality(series)
    assert modality is None


def test_mri_detection_is_untouched(tmp_path):
    series = _write_dicom(tmp_path, modality="MR", series_description="ax t1 mprage")
    modality, _desc, _info = _checker("glioblastoma").detect_modality(series)
    assert modality == "t1"


def _write_valid_cr(directory: Path) -> Path:
    """A CR file stage 01's corruption check will accept, pixels included."""
    directory.mkdir(parents=True, exist_ok=True)
    rows = cols = 8
    ds = Dataset()
    ds.Modality = "CR"
    ds.SeriesDescription = ""
    ds.ProtocolName = ""
    ds.StudyDate = "20200101"
    ds.SOPClassUID = ComputedRadiographyImageStorage
    ds.SOPInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.PatientID = "P68571"
    ds.Rows = rows
    ds.Columns = cols
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.SamplesPerPixel = 1
    ds.PixelRepresentation = 0
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = b"\x00" * (rows * cols * 2)
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = ComputedRadiographyImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    path = directory / "0001.dcm"
    pydicom.dcmwrite(path, ds, enforce_file_format=True)
    return directory


def test_a_valid_cr_series_is_copied(tmp_path):
    """Refusing every non-MR file would drop the only radiograph in the run."""
    patient = tmp_path / "patient"
    _write_valid_cr(patient / "s1")
    _organize(patient, lesion_type="tuberculosis")
    copied = list((tmp_path / "bids_out").rglob("*.dcm"))
    assert len(copied) == 1


def test_second_cr_series_is_excluded_not_lost_silently(tmp_path):
    """Two CR series in one session: one fills the slot, the other is reported."""
    patient = tmp_path / "patient"
    _write_dicom(patient / "s1", modality="CR", series_description="")
    _write_dicom(patient / "s2", modality="CR", series_description="")
    report = _organize(patient, lesion_type="tuberculosis")
    assert len(report["excluded_series"]) == 1
