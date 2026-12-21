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
