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
        """§3.1 gained a fifth arm on 2026-12-25 (Kate): MosMed and MS60 both."""
        assert set(select_sample.LAYOUTS["full"]) == {
            "UPENN-GBM", "clinical-GBM", "MosMed-MS", "clinical-MS", "MS60",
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
        chosen = select_sample.resolve_layout("full", ["clinical-MS", "MS60"])

        assert set(chosen) == {"clinical-MS", "MS60"}

    def test_a_misspelled_arm_is_refused_rather_than_silently_skipped(self):
        """A typo must cost a second, not a survey over ceph that ends empty."""
        with pytest.raises(ValueError, match="clinical-ms"):
            select_sample.resolve_layout("full", ["clinical-ms"])

    def test_the_dry_run_layout_is_kept_so_december_21_can_be_re_derived(self):
        assert select_sample.LAYOUTS["dry-run"]["clinical-GBM"][0] == "clinical_dicom"


class TestNiftiAcquisition:
    """MS60 is NIfTI, so neither of the DICOM signals is available.

    `MRAcquisitionType` does not exist in NIfTI at all, and the header's
    z-spacing is wrong: all 60 volumes claim 1.0 mm over 18-32 slices. The
    authors' supplementary table carries the real figure, committed beside
    this benchmark as `ms60_slice_thickness.csv`.
    """

    def _subject(self, tmp_path, name="Patient-1", files=("1-T1.nii",)):
        subject = tmp_path / name
        subject.mkdir()
        for filename in files:
            (subject / filename).write_bytes(b"")
        return subject

    def test_the_authors_table_decides_the_stratum_not_the_header(self, tmp_path):
        subject = self._subject(tmp_path)

        kind, source = select_sample.subject_acquisition_nifti(
            subject, {"Patient-1": 5.0})

        assert kind == "2D"
        assert source == "1-T1.nii"

    def test_a_three_dimensional_subject_would_be_recognised_as_one(self, tmp_path):
        """The rule is not hardcoded to this cohort's answer."""
        subject = self._subject(tmp_path)

        kind, _source = select_sample.subject_acquisition_nifti(
            subject, {"Patient-1": 1.0})

        assert kind == "3D"

    def test_the_lesion_segmentation_is_not_mistaken_for_the_scan(self, tmp_path):
        """`*-T1.nii` also matches `1-LesionSeg-T1.nii`, and it sorts first.

        A glob would therefore hand back the lesion mask: same grid, same
        header, so nothing downstream would look wrong.
        """
        subject = self._subject(
            tmp_path, files=("1-LesionSeg-T1.nii", "1-T1.nii"))

        _kind, source = select_sample.subject_acquisition_nifti(
            subject, {"Patient-1": 5.0})

        assert source == "1-T1.nii"

    def test_a_subject_missing_from_the_table_is_not_guessed(self, tmp_path):
        subject = self._subject(tmp_path, name="Patient-61")

        kind, source = select_sample.subject_acquisition_nifti(subject, {})

        assert (kind, source) == (None, None)

    def test_a_subject_without_the_scan_is_not_guessed_either(self, tmp_path):
        subject = self._subject(tmp_path, files=("1-LesionSeg-T1.nii",))

        kind, source = select_sample.subject_acquisition_nifti(
            subject, {"Patient-1": 5.0})

        assert (kind, source) == (None, None)


class TestThicknessTable:
    def test_the_committed_table_covers_every_ms60_subject(self):
        """60 subjects on disk, 60 rows — checked against the cohort in 2026-12."""
        table = select_sample.load_thickness_table(
            Path(select_sample.__file__).resolve().parent / "ms60_slice_thickness.csv")

        assert len(table) == 60
        assert table["Patient-1"] == 5.0
        assert all(value >= 3.0 for value in table.values())

    def test_comment_lines_carry_provenance_and_are_not_data(self, tmp_path):
        table_file = tmp_path / "t.csv"
        table_file.write_text("# откуда взято\nsubject,t1_slice_thickness_mm\n"
                              "Patient-1,5\n", encoding="utf-8")

        assert select_sample.load_thickness_table(table_file) == {"Patient-1": 5.0}
