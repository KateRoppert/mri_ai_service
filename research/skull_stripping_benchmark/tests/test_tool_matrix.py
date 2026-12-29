"""Tests for the tool-matrix runner and its analysis.

The heavy parts here are integration territory (real strippers, real volumes,
FSL/FreeSurfer/HD-BET in the container). What is unit-testable is the small
set of pure functions that decide *what gets compared with what* — and those
are exactly where a silent mistake would corrupt every downstream number
without ever raising.
"""
from pathlib import Path

import numpy as np
import pytest
import yaml

import analyze_matrix
import atlas_space
import make_contact_sheet
import run_tool_matrix


# ---------------------------------------------------------------------------
# Dice
# ---------------------------------------------------------------------------

def test_dice_identical_masks_is_one():
    mask = np.zeros((10, 10, 10), bool)
    mask[2:8, 2:8, 2:8] = True
    assert analyze_matrix.dice(mask, mask) == pytest.approx(1.0)


def test_dice_disjoint_masks_is_zero():
    left = np.zeros((10, 10, 10), bool)
    right = np.zeros((10, 10, 10), bool)
    left[0:3] = True
    right[7:10] = True
    assert analyze_matrix.dice(left, right) == pytest.approx(0.0)


def test_dice_half_overlap():
    """A mask twice the size of another, fully containing it: 2*1/(1+2)."""
    small = np.zeros((10, 10, 10), bool)
    big = np.zeros((10, 10, 10), bool)
    small[0:2] = True
    big[0:4] = True
    assert analyze_matrix.dice(small, big) == pytest.approx(2 / 3)


def test_dice_of_two_empty_masks_is_nan_not_one():
    """Two empty masks agree on nothing measurable. Returning 1.0 here would
    quietly award a perfect score to a tool that produced no mask at all."""
    empty = np.zeros((5, 5, 5), bool)
    assert np.isnan(analyze_matrix.dice(empty, empty))


# ---------------------------------------------------------------------------
# Alignment guard
# ---------------------------------------------------------------------------

def test_alignment_ok_zero_when_mask_sits_on_tissue():
    head = np.ones((8, 8, 8))
    mask = np.zeros((8, 8, 8), bool)
    mask[2:6, 2:6, 2:6] = True
    assert atlas_space.alignment_ok(head, mask) == pytest.approx(0.0)


def test_alignment_ok_reports_share_on_background():
    """Half the mask over background must read 0.5 — this is the guard that
    catches an affine and a mask coming from different Stage 05 runs."""
    head = np.zeros((10, 10, 10))
    head[5:] = 100.0
    mask = np.ones((10, 10, 10), bool)
    assert atlas_space.alignment_ok(head, mask) == pytest.approx(0.5)


def test_alignment_ok_empty_mask_is_worst_case():
    head = np.ones((4, 4, 4))
    assert atlas_space.alignment_ok(head, np.zeros((4, 4, 4), bool)) == 1.0


# ---------------------------------------------------------------------------
# Tool params come from the live config, not from a copy
# ---------------------------------------------------------------------------

def test_load_tool_params_reads_the_skull_stripping_step(tmp_path: Path):
    config = tmp_path / "prep.yaml"
    config.write_text(yaml.safe_dump({
        "steps": [
            {"name": "registration", "params": {"tool_params": {"wrong": 1}}},
            {"name": "skull_stripping",
             "params": {"tool_params": {"device": "cuda",
                                        "fractional_intensity": 0.35}}},
        ]
    }))
    params = run_tool_matrix.load_tool_params(config)

    assert params == {"device": "cuda", "fractional_intensity": 0.35}


def test_load_tool_params_without_the_step_is_empty(tmp_path: Path):
    config = tmp_path / "prep.yaml"
    config.write_text(yaml.safe_dump({"steps": [{"name": "reorient"}]}))

    assert run_tool_matrix.load_tool_params(config) == {}


def test_production_config_still_exposes_tool_params():
    """Guards the real file: the matrix is only comparable to production while
    it reads the same parameters production uses."""
    params = run_tool_matrix.load_tool_params(
        atlas_space.PROJECT_ROOT / "configs" / "preprocessing_config.yaml")

    assert "device" in params
    assert "fractional_intensity" in params


# ---------------------------------------------------------------------------
# Contact sheet geometry
# ---------------------------------------------------------------------------

def test_outline_is_the_boundary_only():
    mask = np.zeros((10, 10), bool)
    mask[3:7, 3:7] = True
    edge = make_contact_sheet.outline(mask)

    assert edge.sum() == 12          # 4x4 block minus its 2x2 interior
    assert not edge[4, 4]            # interior stays clear
    assert edge[3, 3]                # corner is on the boundary


def test_outline_of_empty_mask_is_empty():
    assert not make_contact_sheet.outline(np.zeros((6, 6), bool)).any()


def test_axial_levels_reach_below_the_mask():
    """The lowest panel has to sit under the mask, or leftover orbital tissue
    is never on screen — the defect the sheet exists to catch."""
    mask = np.zeros((20, 20, 100), bool)
    mask[5:15, 5:15, 40:80] = True
    levels = make_contact_sheet.pick_axial_levels(mask)

    assert min(levels) < 40
    assert max(levels) <= 80
    assert len(levels) == len(make_contact_sheet.AXIAL_FRACTIONS)


def test_axial_levels_survive_an_empty_mask():
    """A failed strip must not crash the whole sheet."""
    levels = make_contact_sheet.pick_axial_levels(np.zeros((10, 10, 10), bool))

    assert all(0 <= z < 10 for z in levels)


# ---------------------------------------------------------------------------
# CSV merge — one tool's run must not erase the others
# ---------------------------------------------------------------------------

def _row(subject, tool, volume):
    return {"subject": subject, "session": "ses-001", "tool": tool,
            "success": True, "error": "", "seconds": 1.0,
            "mask_volume_ml": volume, "valid": True, "reason": "ok",
            "review_flags": ""}


def test_write_csv_keeps_rows_for_other_tools(tmp_path: Path):
    """Adding a tool to an existing matrix must not clobber it. Overwriting
    is how 48 rows were lost when deepbet was first appended."""
    csv_path = tmp_path / "tool_matrix.csv"
    run_tool_matrix.write_csv(csv_path, [_row("sub-001", "hdbet", 1400),
                                         _row("sub-001", "bet", 1600)])
    run_tool_matrix.write_csv(csv_path, [_row("sub-001", "deepbet", 1500)])

    import csv as _csv
    with csv_path.open() as handle:
        tools = {r["tool"] for r in _csv.DictReader(handle)}

    assert tools == {"hdbet", "bet", "deepbet"}


def test_write_csv_replaces_a_rerun_of_the_same_cell(tmp_path: Path):
    """Re-running one tool on one subject updates that cell, not duplicates it."""
    csv_path = tmp_path / "tool_matrix.csv"
    run_tool_matrix.write_csv(csv_path, [_row("sub-001", "hdbet", 1400)])
    run_tool_matrix.write_csv(csv_path, [_row("sub-001", "hdbet", 1450)])

    import csv as _csv
    with csv_path.open() as handle:
        rows = list(_csv.DictReader(handle))

    assert len(rows) == 1
    assert rows[0]["mask_volume_ml"] == "1450"


# --- Space and the two HD-BET configurations -------------------------------
#
# Since 2026-10-14 stage 05 strips before registration, so the volume a tool
# receives is native, not atlas-space. The matrix therefore has to say which
# space a row was measured in, and the sweep runs HD-BET twice — with the
# augmentation production turned off (KI-102) and without it — to settle on
# both lesion types what twelve glioblastoma subjects could not.


def test_the_no_tta_run_is_a_row_of_its_own_not_an_overwrite(tmp_path: Path):
    """Merge key is (subject, session, tool). Two configurations of one tool
    must differ in `tool`, or the second silently replaces the first — which
    is how 48 rows were lost when deepbet was appended."""
    csv_path = tmp_path / "tool_matrix.csv"
    run_tool_matrix.write_csv(csv_path, [_row("sub-001", "hdbet", 1400),
                                         _row("sub-001", "hdbet_notta", 1403)])

    import csv as _csv
    with csv_path.open() as handle:
        rows = list(_csv.DictReader(handle))

    assert len(rows) == 2
    assert {r["tool"] for r in rows} == {"hdbet", "hdbet_notta"}


def test_every_row_records_the_space_it_was_measured_in(tmp_path: Path):
    """Atlas-space rows (the twelve-subject matrix) and native-space rows (the
    sweep) are not comparable; a matrix that does not say which is which
    invites them to be averaged together."""
    csv_path = tmp_path / "tool_matrix.csv"
    run_tool_matrix.write_csv(csv_path, [{**_row("sub-001", "hdbet", 1400),
                                          "space": "native"}])

    import csv as _csv
    with csv_path.open() as handle:
        rows = list(_csv.DictReader(handle))

    assert "space" in rows[0]
    assert rows[0]["space"] == "native"


def test_hdbet_configurations_are_named_once_and_shared(tmp_path: Path):
    """The tool name and its `disable_tta` must not be spelled in two places:
    a name set in the runner and a flag set in the row would drift."""
    assert run_tool_matrix.hdbet_runs("on") == [("hdbet", False)]
    assert run_tool_matrix.hdbet_runs("off") == [("hdbet_notta", True)]
    assert run_tool_matrix.hdbet_runs("both") == [("hdbet", False),
                                                  ("hdbet_notta", True)]


def test_subjects_come_from_the_run_when_there_are_no_traces(tmp_path: Path):
    """A cascade trace is written after stripping, which is what the sweep
    measures — so for a native-space sweep there are none to read."""
    anat = tmp_path / "nifti" / "sub-001" / "ses-001" / "anat"
    anat.mkdir(parents=True)
    (anat / "sub-001_ses-001_t1.nii.gz").write_bytes(b"")

    assert run_tool_matrix.subjects_for(tmp_path, None, "native") == [
        ("sub-001", "ses-001")]


def test_an_unknown_space_is_refused_rather_than_defaulted():
    with pytest.raises(ValueError, match="nowhere"):
        run_tool_matrix.subjects_for(Path("/tmp"), None, "nowhere")


def test_the_column_order_is_fixed_so_the_csv_stays_diffable(tmp_path: Path):
    """A metric added in the middle would reshuffle every existing column and
    make two matrices impossible to diff."""
    csv_path = tmp_path / "tool_matrix.csv"
    run_tool_matrix.write_csv(csv_path, [_row("sub-001", "hdbet", 1400)])

    header = csv_path.read_text().splitlines()[0].split(",")

    assert header[:7] == ["subject", "session", "tool", "space", "success",
                          "error", "seconds"]
    assert header[-3:] == ["valid", "reason", "review_flags"]


def test_hdbet_tta_off_alone_produces_only_the_notta_row():
    assert [name for name, _ in run_tool_matrix.hdbet_runs("off")] == [
        "hdbet_notta"]


def test_an_unknown_tta_choice_is_refused_rather_than_defaulted():
    with pytest.raises(ValueError, match="sometimes"):
        run_tool_matrix.hdbet_runs("sometimes")


def test_the_atlas_space_still_needs_its_traces(tmp_path: Path):
    """Falling back to the run would silently measure a different cohort."""
    with pytest.raises(ValueError, match="traces"):
        run_tool_matrix.subjects_for(tmp_path, None, "atlas")


def test_a_row_name_is_not_required_to_be_a_stripper():
    """`hdbet_notta` is a row identity; the stripper behind it is `hdbet`.
    Checking row names against STRIPPERS would reject the sweep's own plan."""
    from scripts.preprocessing_steps.skull_stripping.dispatcher import STRIPPERS

    names = [name for name, _ in run_tool_matrix.hdbet_runs("both")]
    assert "hdbet_notta" in names
    assert "hdbet_notta" not in STRIPPERS
