"""A post-contrast T1 that carries no marker is invisible to stage 01 (KI-101).

t1c is the reference modality for glioblastoma, so a study whose contrast scan
cannot be recognised either fails completeness or hands registration the wrong
series — and the segmentation that follows says nothing about it.

Measured on the clinical delivery (342 subjects, barguzin, 2026-12-25): 22
subjects resolved no t1c at all, 7 of 11 in family FO and 6 of 7 in ME against
3 of 175 in BO. The scans are there:

  FO01  sT1W_3D_TFE, TR 7.58 / TE 3.48, at 09:31:10 — and again at 09:48:04,
        same description, same parameters
  ME1   T1W_SE (TR 634, TE 15) at 15:40:48, sT1W_3D_ISO (TR 25, TE 4.6) at
        15:51:35

`ContrastBolusAgent` is empty on every one and no description carries a
contrast marker, so neither source `_detect_contrast` reads says anything. The
only signal left is acquisition order: the post-contrast T1 is the last T1 of
the study.

That signal is weak on its own — in a study with no contrast at all, the last
T1 is simply a T1 — so promotion is hedged on everything that can be checked:
no t1c anywhere in the session, two or more T1 series, matching slice
thickness, and a known time on each. The case it still cannot separate is a
non-contrast study whose T1 was repeated for motion. Hence the log line, which
is tested here too: a guess that cannot be audited afterwards is worse than no
guess.
"""
import importlib.util
import logging
import sys
from pathlib import Path

import pytest

PROJ_ROOT = Path(__file__).parent
SCRIPTS_DIR = PROJ_ROOT / "scripts"
sys.path.insert(0, str(PROJ_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

_spec = importlib.util.spec_from_file_location(
    "reorg01", SCRIPTS_DIR / "01_reorganize_folders.py")
reorg = importlib.util.module_from_spec(_spec)
sys.modules["reorg01"] = reorg
_spec.loader.exec_module(reorg)


def _series(modality, series_time=None, thickness=1.0, description="sT1W_3D_TFE"):
    return reorg.SeriesInfo(
        original_path=Path("/nowhere") / (series_time or "x"),
        patient_id="TEST",
        date="20261225",
        modality=modality,
        series_description=description,
        slice_thickness_mm=thickness,
        series_time=series_time,
    )


def _modalities(series_list):
    return sorted(s.modality or "-" for s in series_list)


# --- The promotion itself --------------------------------------------------

def test_the_later_of_two_matched_t1_series_becomes_t1c():
    """FO01: two `sT1W_3D_TFE`, identical TR/TE, 09:31:10 and 09:48:04."""
    early = _series("t1", series_time="093110")
    late = _series("t1", series_time="094804")

    result = reorg.promote_unmarked_postcontrast([early, _series("t2", "092000"), late])

    assert [s.modality for s in result if s.series_time == "094804"] == ["t1c"]
    assert [s.modality for s in result if s.series_time == "093110"] == ["t1"]


def test_fractional_seconds_in_the_tag_do_not_break_the_comparison():
    """The delivery writes both `154048` and `154048.54000`."""
    series = [_series("t1", "154048.54000"), _series("t1", "155135.85000")]

    result = reorg.promote_unmarked_postcontrast(series)

    assert [s.modality for s in result if s.series_time == "155135.85000"] == ["t1c"]


def test_three_t1_series_promote_only_the_last():
    """Some studies repeat the pre-contrast scan; only one can be the post."""
    series = [_series("t1", "093110"), _series("t1", "094500"), _series("t1", "095500")]

    result = reorg.promote_unmarked_postcontrast(series)

    assert _modalities(result) == ["t1", "t1", "t1c"]
    assert [s.series_time for s in result if s.modality == "t1c"] == ["095500"]


# --- Everything that must stop it ------------------------------------------

def test_a_single_t1_series_is_never_promoted():
    """In a study without contrast the last T1 is simply a T1."""
    result = reorg.promote_unmarked_postcontrast([_series("t1", "093110")])

    assert _modalities(result) == ["t1"]


def test_an_existing_t1c_leaves_the_t1_series_alone():
    """Contrast was already recognised — a guess can only do harm here."""
    series = [_series("t1", "093110"), _series("t1", "094804"),
              _series("t1c", "095500")]

    result = reorg.promote_unmarked_postcontrast(series)

    assert _modalities(result) == ["t1", "t1", "t1c"]


def test_a_thick_2d_t1_followed_by_a_thin_3d_one_is_the_standard_pattern():
    """Measured on all 20 affected subjects: this *is* the glioblastoma protocol.

    FO08 `T1W_FFE` 5 mm at 10:37 then `sT1W_3D_TFE` 1 mm at 10:50; ME1
    `T1W_SE` 5 mm at 15:40 then `sT1W_3D_ISO` 1 mm at 15:51; KA70
    `t1_fl2d_sag_4mm` then `t1_mprage_fs_sag_1mm_iso` 19 minutes later. A rule
    requiring one geometry would reject every one of them.
    """
    series = [_series("t1", "103714", thickness=5.0, description="T1W_FFE"),
              _series("t1", "105026", thickness=1.0, description="sT1W_3D_TFE")]

    result = reorg.promote_unmarked_postcontrast(series)

    assert [s.modality for s in result if s.series_time == "105026"] == ["t1c"]


def test_a_repeat_a_few_minutes_later_is_not_a_contrast_pair():
    """The case the geometry rule could not see: a T1 repeated for motion.

    A technologist repeats the sequence immediately, so the gap is one
    sequence long. Contrast takes time to give and the post scan follows other
    sequences: the shortest gap in the delivery is ten minutes, and the
    longest forty.
    """
    series = [_series("t1", "093110"), _series("t1", "093640")]

    result = reorg.promote_unmarked_postcontrast(series)

    assert _modalities(result) == ["t1", "t1"]


def test_the_gap_is_measured_across_the_hour_boundary():
    """Naive string comparison of HHMMSS would call 10:02 earlier than 09:58."""
    series = [_series("t1", "095800"), _series("t1", "101500")]

    result = reorg.promote_unmarked_postcontrast(series)

    assert [s.modality for s in result if s.series_time == "101500"] == ["t1c"]


def test_a_series_without_an_acquisition_time_is_not_promoted():
    """Without a time there is no order, and order is the entire signal."""
    series = [_series("t1", "093110"), _series("t1", series_time=None)]

    result = reorg.promote_unmarked_postcontrast(series)

    assert _modalities(result) == ["t1", "t1"]


def test_series_of_other_modalities_are_returned_untouched():
    series = [_series("t2", "092000", description="T2W_TSE"),
              _series("t2fl", "092500", description="3D_FLAIR")]

    result = reorg.promote_unmarked_postcontrast(series)

    assert _modalities(result) == ["t2", "t2fl"]
    assert len(result) == 2


# --- The guess has to be auditable -----------------------------------------

def test_the_promotion_names_both_times_in_the_log(caplog):
    """A non-contrast study whose T1 was repeated for motion looks the same.

    That case cannot be separated by any tag we have, so the log line is what
    lets a person check the call afterwards.
    """
    logger = logging.getLogger("test_unmarked_postcontrast")
    series = [_series("t1", "093110"), _series("t1", "094804")]

    with caplog.at_level(logging.INFO):
        reorg.promote_unmarked_postcontrast(series, logger)

    assert "093110" in caplog.text and "094804" in caplog.text


def test_nothing_is_logged_when_nothing_is_promoted(caplog):
    logger = logging.getLogger("test_unmarked_postcontrast")

    with caplog.at_level(logging.INFO):
        reorg.promote_unmarked_postcontrast([_series("t1", "093110")], logger)

    assert caplog.text == ""


# --- The field it depends on ----------------------------------------------

def test_series_info_carries_the_acquisition_time():
    """`SeriesInfo` had no time at all; order could not be asked for."""
    assert _series("t1", "093110").series_time == "093110"


def test_the_acquisition_time_defaults_to_absent():
    """A cohort without the tag must still parse, just never promote."""
    assert reorg.SeriesInfo(original_path=Path("/nowhere"), patient_id="T",
                            date="20261225").series_time is None


def test_the_acquisition_time_is_the_value_not_the_dicom_element(tmp_path):
    """`dcm.get((0x0008, 0x0031))` returns the element, `str()` of it is its repr.

    Read by tuple it yields "(0008,0031) Series Time TM: '093110'" instead of
    "093110". String comparison over those reprs still orders almost right,
    because the time sits inside them — which is exactly why this would have
    survived unnoticed.
    """
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid
    from utils.config_loader import load_series_scoring_config

    series = tmp_path / "s"
    series.mkdir()
    ds = Dataset()
    ds.SeriesDescription = ds.ProtocolName = "t1_mprage_tra"
    ds.Modality = "MR"
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.PatientID = "TEST"
    ds.SeriesTime = "093110"
    ds.SliceThickness = 1.0
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = MRImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    pydicom.dcmwrite(series / "0001.dcm", ds, enforce_file_format=True)

    detector = reorg.ModalityDetector(
        logging.getLogger("t"), scoring_config=load_series_scoring_config())
    _modality, _desc, tech = detector.detect_modality(series)

    assert tech["series_time"] == "093110"


def test_a_genuine_pair_four_minutes_apart_is_missed_on_purpose():
    """ME3 is a real contrast pair the threshold gives up: `T1W_SE` 5.5 mm at
    16:51:55, `sT1W_3D_ISO` 1.0 mm at 16:55:56 — the same protocol as ME1, ME2,
    ME4, ME5 and ME7, with the contrast given straight away.

    Kept as a miss because the two errors do not cost the same. A missed
    promotion is loud: the study fails completeness and a person sees it. A
    false promotion is silent: a non-contrast T1 becomes glioblastoma's
    reference modality and the segmentation runs on it without a sign. The
    rule has to fail towards the first.

    Lowering the threshold would need a second signal — the post-contrast scan
    is usually the markedly thinner one — and that is a rule with its own ways
    of being wrong, for one subject in twenty.
    """
    series = [_series("t1", "165155.47000", thickness=5.5, description="T1W_SE"),
              _series("t1", "165556.03000", thickness=1.0, description="sT1W_3D_ISO")]

    result = reorg.promote_unmarked_postcontrast(series)

    assert _modalities(result) == ["t1", "t1"]
