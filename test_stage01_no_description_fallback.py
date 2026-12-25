"""A series with no description at all must still reach the TR/TE fallback.

`detect_modality` documents a three-level cascade whose level 3 is a technical
parameter fallback (TR/TE/TI). It is unreachable in exactly the case it was
written for: `if not combined_text: return None` fires first, so a series that
carries neither `ProtocolName` nor `SeriesDescription` is dropped before any
parameter is read.

Measured on MosMed Sclerosis (43 subjects, barguzin, 2026-12-25): **not one
series** of 400 probed carries either field, while `MRAcquisitionType`,
`SliceThickness`, TR and TE are present throughout. All 43 subjects therefore
classify as unknown, and the open multiple-sclerosis arm of the skull-stripping
benchmark holds zero usable subjects.

Removing the early return also disarms `_is_excluded_anatomy`, which refuses
non-brain series by matching their text — and there is no text. That matters
here specifically: multiple sclerosis patients are routinely imaged head and
spine in one study, and of those 400 MosMed series `BodyPartExamined` reads
HEAD on 269, **CSPINE on 4**, and is empty on 127. So the tag is the only
anatomy signal left, it does catch spine, and it cannot be required.
"""
import importlib.util
import logging
import sys
from pathlib import Path

import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

PROJ_ROOT = Path(__file__).parent
SCRIPTS_DIR = PROJ_ROOT / "scripts"
# Both: the stage imports its siblings (performance_monitor) by bare name.
sys.path.insert(0, str(PROJ_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

_spec = importlib.util.spec_from_file_location(
    "reorg01", SCRIPTS_DIR / "01_reorganize_folders.py")
reorg = importlib.util.module_from_spec(_spec)
sys.modules["reorg01"] = reorg
_spec.loader.exec_module(reorg)

from utils.config_loader import load_series_scoring_config  # noqa: E402


@pytest.fixture
def detector():
    return reorg.ModalityDetector(
        logging.getLogger("test_no_description_fallback"),
        scoring_config=load_series_scoring_config(),
    )


def _write_series(directory: Path, description="", tr=None, te=None, ti=None,
                  body_part=None, thickness=5.0, contrast=None):
    """One minimal MR DICOM file, enough for detect_modality to read.

    `description` defaults to empty because that is the case under test: MosMed
    writes `ProtocolName` and `SeriesDescription` as empty strings rather than
    omitting them, so `dcm.get(..., 'N/A')` returns '' and not the default.
    """
    directory.mkdir(parents=True, exist_ok=True)
    ds = Dataset()
    ds.SeriesDescription = description
    ds.ProtocolName = description
    ds.Modality = "MR"
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.PatientID = "TEST"
    ds.SliceThickness = thickness
    if tr is not None:
        ds.RepetitionTime = tr
    if te is not None:
        ds.EchoTime = te
    if ti is not None:
        ds.InversionTime = ti
    if body_part is not None:
        ds.BodyPartExamined = body_part
    if contrast is not None:
        ds.ContrastBolusAgent = contrast
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = MRImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    pydicom.dcmwrite(directory / "0001.dcm", ds, enforce_file_format=True)
    return directory


# --- The gap: level 3 must be reachable without a description --------------

def test_a_series_without_any_description_still_gets_a_modality(detector, tmp_path):
    """MosMed T1: TR 500, TE 12, no text anywhere. Today this returns None."""
    series = _write_series(tmp_path / "s", tr=500.0, te=12.0, body_part="HEAD")

    modality, _desc, tech = detector.detect_modality(series)

    assert modality == "t1"
    assert tech["slice_thickness_mm"] == 5.0


def test_a_flair_without_a_description_is_found_by_its_inversion_time(detector, tmp_path):
    """TI > 1500 is the whole of the FLAIR rule, and MosMed FLAIR has it."""
    series = _write_series(tmp_path / "s", tr=9000.0, te=100.0, ti=2500.0,
                           body_part="HEAD")

    modality, _desc, _tech = detector.detect_modality(series)

    assert modality == "t2fl"


def test_contrast_is_still_detected_from_the_tag_when_there_is_no_text(detector, tmp_path):
    """`_detect_contrast` has two sources; only the text one goes missing."""
    series = _write_series(tmp_path / "s", tr=500.0, te=12.0, body_part="HEAD",
                           contrast="GADOVIST")

    modality, _desc, _tech = detector.detect_modality(series)

    assert modality == "t1c"


# --- The hazard it opens: anatomy can no longer be read from the text ------

def test_a_spine_series_without_a_description_is_not_taken_for_a_brain(detector, tmp_path):
    """MS patients get head and cervical spine in one study.

    Spine T1 carries the same TR/TE as brain T1, so the fallback cannot tell
    them apart. Four of 400 probed MosMed series are tagged CSPINE.
    """
    series = _write_series(tmp_path / "s", tr=500.0, te=12.0, body_part="CSPINE")

    modality, _desc, _tech = detector.detect_modality(series)

    assert modality is None


def test_an_absent_body_part_tag_is_not_a_reason_to_refuse(detector, tmp_path):
    """127 of 400 MosMed series leave it empty — a third of the cohort.

    Requiring the tag would trade one silent loss for a smaller silent loss.
    """
    series = _write_series(tmp_path / "s", tr=500.0, te=12.0)

    modality, _desc, _tech = detector.detect_modality(series)

    assert modality == "t1"


def test_the_tag_guard_does_not_touch_a_series_that_has_a_description(detector, tmp_path):
    """Described series keep going through `_is_excluded_anatomy`.

    Changing their behaviour is outside this fix: the text path is what every
    cohort in production relies on, and `BodyPartExamined` is known to be
    wrong on some scanners.
    """
    series = _write_series(tmp_path / "s", description="t1_mprage_tra",
                           tr=500.0, te=12.0, body_part="CSPINE")

    modality, _desc, _tech = detector.detect_modality(series)

    assert modality == "t1"


def test_an_unrecognised_body_part_is_refused_rather_than_guessed(detector, tmp_path):
    """Without text the tag is the only anatomy evidence, so it decides.

    Refusing an unknown value loses nothing that is not already lost today,
    whereas admitting it would let an unlisted non-brain part through.
    """
    series = _write_series(tmp_path / "s", tr=500.0, te=12.0, body_part="LSPINE")

    modality, _desc, _tech = detector.detect_modality(series)

    assert modality is None


def test_a_modality_guessed_without_a_description_says_so_in_the_log(
        detector, tmp_path, caplog):
    """A modality inferred from TR/TE alone must be findable afterwards.

    These series carry no text to recognise them by later, so the log line is
    the only record that the modality was inferred rather than read. Without a
    distinct marker they are indistinguishable from series whose description
    matched a pattern.
    """
    series = _write_series(tmp_path / "s", tr=500.0, te=12.0, body_part="HEAD")

    with caplog.at_level(logging.INFO):
        detector.detect_modality(series)

    assert "technical_params_no_description" in caplog.text
