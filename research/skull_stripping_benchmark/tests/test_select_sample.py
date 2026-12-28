"""The benchmark's subject sample must be reproducible from the repository.

Paper §3.1 promises 20-30 subjects per dataset, stratified, split 20/80 at
subject level. A sample chosen by hand or by an uncommitted script cannot be
re-derived, and §4 is read against it.
"""
import subprocess
import sys
from pathlib import Path

import pytest

import select_sample
from select_sample import (
    classify_acquisition,
    split_validation,
    stratified_sample,
)


class TestClassify:
    def test_the_scanner_s_own_statement_wins(self):
        assert classify_acquisition("3D", 1.1) == "3D"
        assert classify_acquisition("2D", 3.0) == "2D"

    def test_an_empty_tag_falls_back_to_slice_thickness(self):
        """SibBMS P000067 has an empty MRAcquisitionType and 5 mm slices — the
        very subject whose registration diverged by 29 mm (KI-062)."""
        assert classify_acquisition("", 5.0) == "2D"
        assert classify_acquisition(None, 1.0) == "3D"

    def test_nothing_to_go_on_is_not_a_guess(self):
        assert classify_acquisition("", None) is None
        assert classify_acquisition("sagittal", None) is None


class TestSample:
    def _labels(self, n_2d, n_3d):
        return {**{f"a{i}": "2D" for i in range(n_2d)},
                **{f"b{i}": "3D" for i in range(n_3d)}}

    def test_both_strata_are_represented_as_evenly_as_the_data_allows(self):
        picked = stratified_sample(self._labels(50, 50), size=20, seed=7)

        kinds = [k for k in picked.values()]
        assert len(picked) == 20
        assert kinds.count("2D") == 10 and kinds.count("3D") == 10

    def test_a_thin_stratum_is_taken_whole_and_the_rest_is_topped_up(self):
        """Refusing to fill the quota would silently shrink the sample."""
        picked = stratified_sample(self._labels(3, 50), size=20, seed=7)

        kinds = list(picked.values())
        assert len(picked) == 20
        assert kinds.count("2D") == 3 and kinds.count("3D") == 17

    def test_the_same_seed_picks_the_same_subjects(self):
        a = stratified_sample(self._labels(50, 50), size=20, seed=7)
        b = stratified_sample(self._labels(50, 50), size=20, seed=7)
        c = stratified_sample(self._labels(50, 50), size=20, seed=8)

        assert a == b
        assert a != c, "a different seed must give a different draw"

    def test_unclassified_subjects_are_never_sampled(self):
        labels = {**self._labels(10, 10), "unknown": None}

        picked = stratified_sample(labels, size=21, seed=7)

        assert "unknown" not in picked
        assert len(picked) == 20


class TestSplit:
    def test_the_split_is_by_subject_and_keeps_both_kinds_in_validation(self):
        picked = {f"a{i}": "2D" for i in range(10)} | {f"b{i}": "3D" for i in range(10)}

        validation, test = split_validation(picked, fraction=0.2, seed=7)

        assert len(validation) == 4 and len(test) == 16
        assert not (set(validation) & set(test))
        assert set(validation.values()) == {"2D", "3D"}

    def test_an_empty_sample_is_two_empty_splits_and_not_a_crash(self):
        """A dataset where no subject could be classified yields nothing to
        split. On 2026-12-21 this raised `max() iterable argument is empty`
        mid-run and took the whole survey down with it, after two datasets had
        already been surveyed — so one unreadable dataset discarded the work
        done on the others."""
        assert split_validation({}, fraction=0.2, seed=7) == ({}, {})

    def test_rounding_never_empties_validation(self):
        picked = {"a0": "2D", "b0": "3D", "b1": "3D"}

        validation, test = split_validation(picked, fraction=0.2, seed=7)

        assert len(validation) >= 1 and len(test) >= 1


def test_the_series_classifier_loads_in_a_bare_interpreter():
    """Load the detector the way the command line does, not the way pytest does.

    Two separate import failures hit this on 2026-12-21, at two different lines
    of one chain: `01_reorganize_folders.py` imports `scripts.performance_monitor`
    (needs the repository root) and the `scripts/metadata_extractor.py` it pulls
    in does a bare `from performance_monitor import ...` (needs `scripts/`).

    An in-process test cannot see either one. `tests/conftest.py` puts both
    paths on `sys.path` before anything is imported, so the lazy `_detector()`
    would succeed under pytest while `python -I select_sample.py` dies on its
    first call. Hence the subprocess: `-I` reproduces the real invocation.
    """
    bench_dir = Path(select_sample.__file__).resolve().parent
    code = (
        f"import sys; sys.path.insert(0, {str(bench_dir)!r});"
        "import select_sample;"
        "assert callable(select_sample._detector().detect_modality);"
        "print('loaded')"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code],
                          capture_output=True, text=True, timeout=300)

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "loaded" in proc.stdout


class TestLayouts:
    """Where the cohorts live differs by machine, and that is not a detail.

    The dry run of 2026-12-21 drew from this laptop's partial copies — UPENN 4
    subjects, MosMed 3, SibBMS 3 — because that is all it holds. The full
    cohorts are on barguzin. A map hardcoded to one machine silently draws the
    wrong sample on the other: `survey()` skips a missing directory with a
    printed line, so a sample of four reads as a successful run.
    """

    def test_the_full_layout_carries_every_arm_the_paper_promises(self):
        """Four arms. A fifth was added and dropped the same day (Kate).

        MS60 was taken on as a second open MS cohort while MosMed looked
        unusable, then dropped once it turned out to ship **no spatial
        geometry at all**: qform_code and sform_code are 0 on all 60 volumes
        and the voxel size reads 1 mm isotropic against a real 0.4-1 mm
        in-plane and 3-6 mm slice. The in-plane figure appears nowhere in the
        dataset or its paper, and the scans come from 20 different centres, so
        it cannot be reconstructed. Stage 05 registers by the affine, and the
        benchmark reports brain volume in ml — a quantity that would then be
        an artefact of whatever field of view we assumed.
        """
        assert set(select_sample.LAYOUTS["full"]) == {
            "UPENN-GBM", "clinical-GBM", "MosMed-MS", "clinical-MS",
        }

    def test_every_arm_names_a_lesion_type_the_benchmark_knows(self):
        for layout in select_sample.LAYOUTS.values():
            for name, arm in layout.items():
                assert arm.lesion_type in select_sample.REFERENCE_MODALITY, name
                assert arm.depth >= 1, name

    def test_the_clinical_arm_leaves_out_the_public_cohort_filed_inside_it(self):
        """`from_dropbox/dicom` holds UPENN beside the eight clinical families.

        A second copy of the public cohort sits at `from_dropbox/dicom/UPENN`,
        identical to `from_dropbox/UPENN` down to the subject list. Walking the
        delivery at depth 2 therefore swept 207 public subjects into the
        clinical arm: the first survey on barguzin drew its 24 from 549
        subjects instead of 342.
        """
        assert select_sample.LAYOUTS["full"]["clinical-GBM"].exclude == frozenset({"UPENN"})


class TestSubjectDirs:
    def _delivery(self, tmp_path):
        for family, subject in (("BA", "BA2"), ("BO", "BO-10"), ("UPENN", "Upenn-gbm-00022")):
            (tmp_path / family / subject).mkdir(parents=True)
        (tmp_path / "missed_data.docx").write_text("не каталог")
        return tmp_path

    def test_an_excluded_family_contributes_no_subjects(self, tmp_path):
        found = select_sample.subject_dirs(self._delivery(tmp_path), depth=2,
                                           exclude=frozenset({"UPENN"}))

        assert [p.name for p in found] == ["BA2", "BO-10"]

    def test_without_an_exclusion_every_family_counts(self, tmp_path):
        found = select_sample.subject_dirs(self._delivery(tmp_path), depth=2)

        assert len(found) == 3

    def test_loose_files_beside_the_families_are_not_subjects(self, tmp_path):
        found = select_sample.subject_dirs(self._delivery(tmp_path), depth=1)

        assert "missed_data.docx" not in [p.name for p in found]

    def test_only_restricts_the_run_to_the_named_arms(self):
        chosen = select_sample.resolve_layout("full", ["clinical-MS", "MosMed-MS"])

        assert set(chosen) == {"clinical-MS", "MosMed-MS"}

    def test_a_misspelled_arm_is_refused_rather_than_silently_skipped(self):
        """A typo must cost a second, not a survey over ceph that ends empty."""
        with pytest.raises(ValueError, match="clinical-ms"):
            select_sample.resolve_layout("full", ["clinical-ms"])

    def test_the_dry_run_layout_is_kept_so_december_21_can_be_re_derived(self):
        assert select_sample.LAYOUTS["dry-run"]["clinical-GBM"][0] == "clinical_dicom"


# --- Parity with the pipeline's own series classification ------------------
#
# The survey labels a subject by its *reference* modality — t1c for
# glioblastoma — so whatever the pipeline would or would not recognise as that
# series decides whether the subject enters the draw at all. The benchmark
# therefore runs stage 01's detector rather than a copy of its rules. Two
# things sat outside that detector and were missed:
#
#   1. Since KI-101 a post-contrast T1 with no marker is promoted to t1c at
#      **session** level, by `promote_unmarked_postcontrast`. A per-series
#      detector cannot make that call. 22 of 342 clinical glioblastoma
#      subjects were counted as unresolved for want of it.
#   2. `ModalityDetector` takes the anatomy and sequence exclusions as a
#      constructor argument. The survey passed none, so a cervical-spine T1 —
#      routine in a multiple sclerosis study — was eligible to become the
#      series a subject is labelled by.

import logging

import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid


def _write_series(directory: Path, *, description="t1_mprage_tra",
                  series_time=None, study_date=None, acquisition_type="3D",
                  thickness=1.0, body_part="HEAD", contrast=None) -> Path:
    """One minimal MR series, enough for the real detector to read."""
    directory.mkdir(parents=True, exist_ok=True)
    ds = Dataset()
    ds.SeriesDescription = ds.ProtocolName = description
    ds.Modality = "MR"
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.PatientID = "TEST"
    ds.MRAcquisitionType = acquisition_type
    ds.SliceThickness = thickness
    ds.BodyPartExamined = body_part
    if series_time is not None:
        ds.SeriesTime = series_time
    if study_date is not None:
        ds.StudyDate = study_date
    if contrast is not None:
        ds.ContrastBolusAgent = contrast
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = MRImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    pydicom.dcmwrite(directory / "0001.dcm", ds, enforce_file_format=True)
    return directory


@pytest.fixture
def detector():
    return select_sample._detector()


class TestSessionLevelPromotion:
    """KI-101, seen from the benchmark rather than from the pipeline."""

    def test_an_unmarked_post_contrast_t1_counts_as_the_reference_modality(
            self, tmp_path, detector):
        """FO08's shape: a thick 2D T1, then a thin 3D volume 13 minutes later.

        No contrast marker, empty ContrastBolusAgent — the pipeline promotes
        the later series to t1c on the time gap alone, and the subject is a
        usable glioblastoma subject. Counting it as unresolved understated the
        clinical arm's pool by 19 subjects.
        """
        subject = tmp_path / "FO08"
        _write_series(subject / "s1_t1w_ffe", description="T1W_FFE",
                      series_time="103714", study_date="20261225",
                      acquisition_type="2D", thickness=5.0)
        _write_series(subject / "s2_st1w_3d_tfe", description="sT1W_3D_TFE",
                      series_time="105026", study_date="20261225",
                      acquisition_type="3D", thickness=1.0)

        kind, series = select_sample.subject_acquisition(subject, "t1c", detector)

        assert kind == "3D"
        assert series == "s2_st1w_3d_tfe"

    def test_the_benchmark_inherits_the_pipelines_eight_minute_threshold(
            self, tmp_path, detector):
        """ME3: a genuine contrast pair four minutes apart, given up on purpose.

        The survey must not hold a second, looser copy of the rule. If the
        pipeline will not resolve a t1c for this subject, the benchmark has no
        business drawing it as one — the subject would be measured on a series
        the pipeline never hands stage 05.
        """
        subject = tmp_path / "ME3"
        _write_series(subject / "s1_t1w_se", description="T1W_SE",
                      series_time="165155.47000", study_date="20261225",
                      acquisition_type="2D", thickness=5.5)
        _write_series(subject / "s2_st1w_3d_iso", description="sT1W_3D_ISO",
                      series_time="165556.03000", study_date="20261225",
                      acquisition_type="3D", thickness=1.0)

        assert select_sample.subject_acquisition(subject, "t1c", detector) == (None, None)

    def test_two_studies_of_one_subject_are_not_one_session(
            self, tmp_path, detector):
        """A follow-up months later is a second session, not a contrast pair.

        The promotion is a session-level decision, and a subject directory can
        hold several studies. Compared across the whole subject, two single-T1
        studies look exactly like a pre/post pair: same clock gap, no t1c
        anywhere. Grouping by date is what keeps the survey from inventing a
        contrast series out of a follow-up.
        """
        subject = tmp_path / "BO-104"
        _write_series(subject / "first_t1", series_time="103714",
                      study_date="20230325")
        _write_series(subject / "second_t1", series_time="105026",
                      study_date="20230410")

        assert select_sample.subject_acquisition(subject, "t1c", detector) == (None, None)

    def test_the_session_date_is_read_from_a_dated_folder(
            self, tmp_path, detector):
        """UPENN names its session folders `MM-DD-YYYY-...` and ships no StudyDate.

        Stage 01 resolves the date from a dated ancestor folder first and only
        then from the tags. Reading the tags alone would file every UPENN
        series under one undated group, merging a patient's sessions.
        """
        subject = tmp_path / "UPENN-GBM-00036"
        session = subject / "03-08-2012-NA-BrainTumor-13096"
        _write_series(session / "s1_t1", description="T1W_FFE",
                      series_time="103714", acquisition_type="2D", thickness=5.0)
        _write_series(session / "s2_t1", description="sT1W_3D_TFE",
                      series_time="105026", acquisition_type="3D", thickness=1.0)

        kind, series = select_sample.subject_acquisition(subject, "t1c", detector)

        assert (kind, series) == ("3D", "s2_t1")

    def test_a_marked_t1c_is_still_the_series_the_subject_is_labelled_by(
            self, tmp_path, detector):
        """The ordinary path must be untouched: a real t1c wins over a guess."""
        subject = tmp_path / "BO-10"
        _write_series(subject / "s1_t1", series_time="103714",
                      study_date="20261225", acquisition_type="2D", thickness=5.0)
        _write_series(subject / "s2_t1", series_time="105026",
                      study_date="20261225", acquisition_type="2D", thickness=4.0)
        _write_series(subject / "s3_t1_ce", description="t1_mprage_ce",
                      series_time="110000", study_date="20261225",
                      acquisition_type="3D", thickness=1.0)

        kind, series = select_sample.subject_acquisition(subject, "t1c", detector)

        assert (kind, series) == ("3D", "s3_t1_ce")


class TestDetectorParity:
    def test_the_detector_carries_the_pipelines_anatomy_exclusions(
            self, tmp_path, detector):
        """A cervical spine T1 must not become a multiple sclerosis subject's
        reference series.

        MS patients are routinely imaged head and spine in one study, and
        `configs/series_scoring.yaml` lists spine, cervical, pituitary, orbit
        and neck for exactly that reason. The exclusion is a constructor
        argument of `ModalityDetector`, so a survey that omits it silently
        keeps those series — and then reports the subject's acquisition kind
        from a spine slab.
        """
        subject = tmp_path / "P000067"
        _write_series(subject / "s1_cervical",
                      description="t1_tse_sag cervical spine",
                      series_time="103714", study_date="20261225",
                      acquisition_type="2D", thickness=3.0)

        assert select_sample.subject_acquisition(subject, "t1", detector) == (None, None)
