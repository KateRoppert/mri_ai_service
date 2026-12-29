"""Farms of symlinks are how the pipeline is handed a cohort it cannot select.

Stage 01 takes an input directory and processes what it finds; there is no
subject filter, only `max_subjects`, which takes the first N. A farm of
symlinks is the project's existing answer — `Med_test/test500` is one — and
here it does a second job the sweep needs: it gathers an arm that physically
lives in more than one place.

The clinical glioblastoma arm is exactly that case. 85 KA subjects sit in the
shared delivery, and KA117-KA152 sit beside it in `Med_test/KA_117_152`,
because `from_dropbox` belongs to `root:storage` and the group has no write
bit. The full UPENN cohort has the same shape for a different reason: 630
subjects live in a TCIA download directory there is no reason to write into.

A farm that comes out short reads as success — nothing downstream knows how
many subjects it should have seen. So every way of coming out short is an
error here, not a warning.
"""
import pytest

import build_farms
import select_sample


def _arm(**kwargs):
    base = {"relative": "dicom", "lesion_type": "glioblastoma", "depth": 2}
    base.update(kwargs)
    return select_sample.Arm(**base)


class TestTwoRoots:
    def test_a_farm_gathers_an_arm_that_lives_in_two_places(self, tmp_path):
        """85 KA in the delivery plus 33 beside it, in one farm."""
        (tmp_path / "dicom" / "KA" / "KA01").mkdir(parents=True)
        (tmp_path / "KA_117_152" / "KA117").mkdir(parents=True)

        links = build_farms.build_farm(
            _arm(extra_roots=(("KA_117_152", 1),)), tmp_path, tmp_path / "farm")

        assert sorted(p.name for p in links) == ["KA01", "KA117"]
        assert (tmp_path / "farm" / "KA117").resolve() == (
            tmp_path / "KA_117_152" / "KA117")

    def test_an_extra_root_carries_its_own_depth(self, tmp_path):
        """The delivery groups subjects by family (depth 2); the transferred KA
        sit directly in their directory (depth 1). One arm, two depths.

        Each root states its own depth, rather than a second parallel tuple of
        depths: a root added without its depth would then silently take the
        wrong one, and a farm that comes out short reads as success.
        """
        (tmp_path / "dicom" / "KA" / "KA01").mkdir(parents=True)
        (tmp_path / "flat" / "KA117").mkdir(parents=True)

        links = build_farms.build_farm(
            _arm(extra_roots=(("flat", 1),)), tmp_path, tmp_path / "farm")

        assert sorted(p.name for p in links) == ["KA01", "KA117"]


class TestShortFarmIsAnError:
    def test_a_name_in_two_roots_is_refused_rather_than_silently_shadowed(
            self, tmp_path):
        """Taking either one drops the other, and the farm is one link short.

        This is not hypothetical for the clinical arm: the delivery holds KA12,
        KA13, KA14, and the transferred set starts at KA117 — close enough that
        a future transfer could collide.
        """
        (tmp_path / "dicom" / "KA" / "KA117").mkdir(parents=True)
        (tmp_path / "KA_117_152" / "KA117").mkdir(parents=True)

        with pytest.raises(ValueError, match="KA117"):
            build_farms.build_farm(
                _arm(extra_roots=(("KA_117_152", 1),)), tmp_path,
                tmp_path / "farm")

    def test_a_missing_root_is_refused_with_its_path(self, tmp_path):
        """A mistyped root would otherwise cost a full run that ends short."""
        (tmp_path / "dicom" / "KA" / "KA01").mkdir(parents=True)

        with pytest.raises(FileNotFoundError, match="KA_117_152"):
            build_farms.build_farm(
                _arm(extra_roots=(("KA_117_152", 1),)), tmp_path,
                tmp_path / "farm")

    def test_loose_files_beside_the_subjects_are_not_linked(self, tmp_path):
        """The delivery ships `missed_data.docx` and friends."""
        (tmp_path / "dicom" / "KA" / "KA01").mkdir(parents=True)
        (tmp_path / "dicom" / "KA" / "notes.docx").write_text("не субъект")

        links = build_farms.build_farm(_arm(), tmp_path, tmp_path / "farm")

        assert [p.name for p in links] == ["KA01"]

    def test_the_excluded_family_is_still_excluded(self, tmp_path):
        """`from_dropbox/dicom` holds a second copy of UPENN inside it."""
        (tmp_path / "dicom" / "KA" / "KA01").mkdir(parents=True)
        (tmp_path / "dicom" / "UPENN" / "Upenn-gbm-00022").mkdir(parents=True)

        links = build_farms.build_farm(
            _arm(exclude=frozenset({"UPENN"})), tmp_path, tmp_path / "farm")

        assert [p.name for p in links] == ["KA01"]


class TestRerun:
    def test_an_existing_correct_link_is_reused(self, tmp_path):
        """Rebuilding a farm must not churn links the pipeline may be reading."""
        (tmp_path / "dicom" / "KA" / "KA01").mkdir(parents=True)
        arm, farm = _arm(), tmp_path / "farm"

        first = build_farms.build_farm(arm, tmp_path, farm)
        before = first[0].lstat().st_mtime_ns
        again = build_farms.build_farm(arm, tmp_path, farm)

        assert [p.name for p in again] == ["KA01"]
        assert again[0].lstat().st_mtime_ns == before, "ссылка пересоздана зря"

    def test_a_link_pointing_somewhere_else_is_repointed(self, tmp_path):
        """A root that moved must not leave the farm aimed at the old place."""
        (tmp_path / "dicom" / "KA" / "KA01").mkdir(parents=True)
        (tmp_path / "old").mkdir()
        farm = tmp_path / "farm"
        farm.mkdir()
        (farm / "KA01").symlink_to(tmp_path / "old")

        links = build_farms.build_farm(_arm(), tmp_path, farm)

        assert links[0].resolve() == tmp_path / "dicom" / "KA" / "KA01"

    def test_a_real_directory_in_the_farm_is_refused_not_replaced(self, tmp_path):
        """Deleting real data to make room for a link is never right."""
        (tmp_path / "dicom" / "KA" / "KA01").mkdir(parents=True)
        farm = tmp_path / "farm"
        (farm / "KA01").mkdir(parents=True)

        with pytest.raises(FileExistsError, match="KA01"):
            build_farms.build_farm(_arm(), tmp_path, farm)


class TestSizeCheck:
    def test_a_farm_short_of_its_cohort_is_reported(self):
        """630 UPENN subjects are expected; 207 means the old working copy."""
        assert "недобор" in build_farms.check_size("UPENN-GBM", 207)

    def test_a_farm_of_the_right_size_is_silent(self):
        assert build_farms.check_size("UPENN-GBM", 630) == ""

    def test_the_clinical_arm_has_room_for_the_transferred_subjects(self):
        """339 before the KA transfer, ~370 after: both are acceptable."""
        assert build_farms.check_size("clinical-GBM", 342) == ""
        assert build_farms.check_size("clinical-GBM", 375) == ""

    def test_an_unexpected_arm_name_is_not_judged(self):
        """A layout the table says nothing about must not fail the run."""
        assert build_farms.check_size("dry-run-thing", 4) == ""


class TestFullLayout:
    """The arm map decides what the farms contain, so it is pinned here."""

    def test_the_glioblastoma_arm_reads_the_whole_upenn_download(self):
        """630 subjects in the TCIA download, not the 207 of the working copy.

        The working copy under `from_dropbox/UPENN` was what every survey up to
        2026-12-28 read, and the full cohort was on the same machine the whole
        time. It also covers all 247 subjects of the external metrics table,
        which the working copy did not.
        """
        arm = select_sample.LAYOUTS["full"]["UPENN-GBM"]

        assert arm.relative.endswith("UPENN-GBM")
        assert "nbia" in arm.relative
        assert arm.depth == 1

    def test_the_clinical_arm_gathers_both_of_its_roots(self):
        """`from_dropbox` is root-owned and read-only, so KA117-KA152 live
        beside it and the arm has to reach into both places."""
        arm = select_sample.LAYOUTS["full"]["clinical-GBM"]

        assert arm.extra_roots == (("Med_test/KA_117_152", 1),)
        assert arm.exclude == frozenset({"UPENN"})

    def test_every_root_of_every_arm_states_a_depth(self):
        """A root without its depth would read the wrong level silently."""
        for name, arm in select_sample.LAYOUTS["full"].items():
            for relative, depth in build_farms.arm_roots(arm):
                assert isinstance(depth, int) and depth >= 1, f"{name}: {relative}"
