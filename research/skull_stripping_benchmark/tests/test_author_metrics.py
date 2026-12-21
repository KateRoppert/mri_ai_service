"""The numbers paper §3.7 cites must be recomputable from the CSVs.

Written because the recalibration of 2026-12-21 was first done with throwaway
scripts: the paper quoted 48/48, 57.5 % and 10.3 % while nothing in the
repository could regenerate them.
"""
import pandas as pd
import pytest

from author_metrics import (
    catastrophe_keys,
    clean_subset,
    score_rule,
    volume_band,
)

KEY = ["method", "cohort", "subject_id"]


def _consistency(rows):
    return pd.DataFrame(rows, columns=[*KEY, "mean_pairwise_dice", "min_pairwise_dice",
                                       "mask_volume_mean_mm3"])


def _images(rows):
    return pd.DataFrame(rows, columns=[*KEY, "modality", "mask_volume_mm3",
                                       "largest_component_fraction_of_mask",
                                       "boundary_touch_fraction_of_mask"])


def test_a_tool_that_disagrees_with_its_own_masks_is_a_catastrophe():
    cons = _consistency([
        ["HD-BET", "private", "A1", 0.30, 0.07, 1_800_000.0],
        ["HD-BET", "private", "A2", 0.98, 0.96, 1_800_000.0],
    ])

    assert catastrophe_keys(cons) == {("HD-BET", "private", "A1")}


def test_a_catastrophe_counts_once_even_when_only_one_of_its_images_is_flagged():
    """Sensitivity is per (subject, tool), not per image.

    A tool can fail on one modality of four; flagging that one image is a
    catch. Counting per image would mix "caught the pair" with "how many of
    its images look wrong" and silently understate sensitivity.
    """
    cons = _consistency([["BET", "private", "A1", 0.30, 0.07, 1_800_000.0]])
    images = _images([
        ["BET", "private", "A1", "T1", 1_800_000.0, 1.0, 0.0],      # plausible
        ["BET", "private", "A1", "T2", 1_800_000.0, 1.0, 0.0],      # plausible
        ["BET", "private", "A1", "T1CE", 1_800_000.0, 1.0, 0.0],    # plausible
        ["BET", "private", "A1", "FLAIR", 90_000.0, 1.0, 0.0],      # collapsed
    ])
    manifest = pd.DataFrame(columns=["cohort", "subject_id", "selection_stratum"])

    scored = score_rule(images, cons, manifest, min_ml=1200, max_ml=2400, edge_touch=0.005)

    assert scored["catastrophes_caught"] == 1
    assert scored["catastrophes_total"] == 1
    assert scored["sensitivity"] == pytest.approx(1.0)


def test_controls_are_scored_separately_from_the_cohort():
    cons = _consistency([
        ["BET", "private", "C1", 0.98, 0.96, 1_800_000.0],
        ["BET", "private", "X1", 0.98, 0.96, 1_800_000.0],
    ])
    images = _images([
        ["BET", "private", "C1", "T1", 1_800_000.0, 1.0, 0.0],   # inside the band
        ["BET", "private", "X1", "T1", 2_900_000.0, 1.0, 0.0],   # outside it
    ])
    manifest = pd.DataFrame([["private", "C1", "CENTRAL_CONTROL"]],
                            columns=["cohort", "subject_id", "selection_stratum"])

    scored = score_rule(images, cons, manifest, min_ml=1200, max_ml=2400, edge_touch=0.005)

    assert scored["control_pairs_touched"] == pytest.approx(0.0)
    assert scored["cohort_flagged"] == pytest.approx(0.5)


def test_the_clean_subset_drops_self_inconsistent_and_hard_failed_pairs():
    cons = _consistency([
        ["HD-BET", "private", "A1", 0.98, 0.96, 1_800_000.0],   # keep
        ["HD-BET", "private", "A2", 0.80, 0.70, 1_800_000.0],   # inconsistent
        ["HD-BET", "private", "A3", 0.99, 0.98, 100_000.0],     # hard-gate failure
    ])
    images = _images([
        ["HD-BET", "private", "A1", "T1", 1_800_000.0, 1.0, 0.0],
        ["HD-BET", "private", "A2", "T1", 1_800_000.0, 1.0, 0.0],
        ["HD-BET", "private", "A3", "T1", 100_000.0, 1.0, 0.0],
    ])

    clean = clean_subset(cons, images)

    assert list(clean["subject_id"]) == ["A1"]


def test_the_band_is_read_off_the_clean_subset_percentiles():
    clean = pd.DataFrame({"mask_volume_mean_mm3": [1_400_000.0 + 1000 * i for i in range(1001)]})

    lo, hi = volume_band(clean, lo_q=0.0, hi_q=1.0)

    assert (lo, hi) == pytest.approx((1400.0, 2400.0))
