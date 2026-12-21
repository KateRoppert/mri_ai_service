#!/usr/bin/env python3
"""Recompute the review-gate calibration of 2026-12-21 from the author's metrics.

Paper §3.7 cites numbers measured over 9760 masks: 48/48 catastrophes caught,
0 % of control pairs touched, 10.3 % of the cohort flagged, a clean-subset band
of 1385-2238 ml. This script is where those numbers come from, so they can be
checked rather than trusted.

**The input CSVs are not in git.** They carry subject-level identifiers of a
private clinical cohort and paths on the author's server, and research data in
this project lives outside the repository by convention. Expected layout:

    <metrics-dir>/image_metrics_v1.csv
    <metrics-dir>/subject_method_consistency_v1.csv
    <metrics-dir>/selection_manifest_v1.csv
    <metrics-dir>/SHA256SUMS

As kept on this project's machine: /home/ubuntu/ss_experiment/author_metrics/

**Why the labels come from self-consistency and not from the selection
manifest.** The manifest nominated its 41 subjects *by threshold* on these same
metrics, so scoring thresholds against it would be fitting thresholds to
thresholds. The pairwise Dice between one tool's own masks across the four
modalities of one subject took no part in that nomination, needs no reference
mask, and a tool whose T1 and T2 masks of one head agree at 0.07 is wrong on at
least one of them. That is the only non-circular label available here.

Usage:
    python author_metrics.py --metrics-dir /home/ubuntu/ss_experiment/author_metrics
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import pandas as pd

KEY = ["method", "cohort", "subject_id"]

# Catastrophe gates, mirrored from skull_stripping/validation.py. Kept as
# explicit arguments rather than imported: this script must be able to score
# the gates as they were on any given date, including after the module moves on.
HARD_MIN_ML = 300.0
HARD_MAX_ML = 2500.0
HARD_MIN_DOMINANT = 0.70

# A tool disagreeing with itself below this is wrong on at least one modality.
CATASTROPHE_DICE = 0.5
# "Probably correct" for the purpose of reading a plausible volume off the data.
CLEAN_DICE = 0.95

FILES = {
    "images": "image_metrics_v1.csv",
    "consistency": "subject_method_consistency_v1.csv",
    "manifest": "selection_manifest_v1.csv",
}


def load_metrics(metrics_dir) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the three CSVs. Returns (images, consistency, manifest)."""
    d = Path(metrics_dir)
    missing = [name for name in FILES.values() if not (d / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{d} is missing {', '.join(missing)} — see this module's docstring "
            "for the expected layout; the CSVs are deliberately not in git"
        )
    return (pd.read_csv(d / FILES["images"]),
            pd.read_csv(d / FILES["consistency"]),
            pd.read_csv(d / FILES["manifest"]))


def catastrophe_keys(consistency: pd.DataFrame,
                     dice_threshold: float = CATASTROPHE_DICE) -> Set[tuple]:
    """(method, cohort, subject) pairs where a tool contradicts its own masks."""
    broken = consistency[consistency["min_pairwise_dice"] < dice_threshold]
    return set(map(tuple, broken[KEY].to_numpy()))


def _hard_failed(images: pd.DataFrame) -> pd.Series:
    """Per-(method, cohort, subject): did any image trip a catastrophe gate?"""
    ml = images["mask_volume_mm3"] / 1000.0
    failed = (
        (ml < HARD_MIN_ML) | (ml > HARD_MAX_ML)
        | (images["largest_component_fraction_of_mask"] < HARD_MIN_DOMINANT)
    )
    return images.assign(_hard=failed).groupby(KEY)["_hard"].any()


def clean_subset(consistency: pd.DataFrame, images: pd.DataFrame,
                 dice_cut: float = CLEAN_DICE) -> pd.DataFrame:
    """Pairs a tool agrees with itself on and no catastrophe gate rejected.

    This is the stand-in for "probably correct" that lets a plausible volume be
    read off the data without a reference mask or visual review.
    """
    hard = _hard_failed(images)
    joined = consistency.merge(hard.rename("_hard"), on=KEY, how="left")
    joined["_hard"] = joined["_hard"].fillna(False)
    return joined[(joined["mean_pairwise_dice"] >= dice_cut) & ~joined["_hard"]]


def volume_band(clean: pd.DataFrame, lo_q: float = 0.005,
                hi_q: float = 0.995) -> Tuple[float, float]:
    """The clean subset's volume percentiles, in millilitres."""
    ml = clean["mask_volume_mean_mm3"] / 1000.0
    return float(ml.quantile(lo_q)), float(ml.quantile(hi_q))


def score_rule(images: pd.DataFrame, consistency: pd.DataFrame,
               manifest: pd.DataFrame, *, min_ml: float, max_ml: float,
               edge_touch: float) -> Dict[str, Optional[float]]:
    """Score one review rule: sensitivity, controls touched, cohort flagged.

    Everything is counted per (method, cohort, subject), never per image. A tool
    can fail on one modality of four, so flagging that one image is a catch;
    counting per image would understate sensitivity and conflate it with how
    many of a pair's images look wrong.
    """
    ml = images["mask_volume_mm3"] / 1000.0
    flagged = (
        (ml < min_ml) | (ml > max_ml)
        | (images["boundary_touch_fraction_of_mask"] > edge_touch)
    )
    per_pair = images.assign(_flag=flagged).groupby(KEY)["_flag"].any()

    broken = catastrophe_keys(consistency)
    caught = sum(1 for key in broken if bool(per_pair.get(key, False)))

    controls = set()
    if len(manifest):
        rows = manifest[manifest["selection_stratum"] == "CENTRAL_CONTROL"]
        controls = set(map(tuple, rows[["cohort", "subject_id"]].to_numpy()))
    control_flags = [bool(v) for k, v in per_pair.items()
                     if (k[1], k[2]) in controls]

    return {
        "catastrophes_caught": caught,
        "catastrophes_total": len(broken),
        "sensitivity": caught / len(broken) if broken else None,
        "control_pairs_touched": (sum(control_flags) / len(control_flags)
                                  if control_flags else None),
        "control_pairs": len(control_flags),
        "cohort_flagged": float(per_pair.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metrics-dir", type=Path, required=True)
    args = parser.parse_args()

    images, consistency, manifest = load_metrics(args.metrics_dir)
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f} %"

    print(f"masks {len(images)} · pairs {len(consistency)} · "
          f"subjects {images['subject_id'].nunique()} · "
          f"tools {sorted(images['method'].unique())}")
    print("cohorts:", images.groupby("cohort")["subject_id"].nunique().to_dict())

    clean = clean_subset(consistency, images)
    lo, hi = volume_band(clean)
    print(f"\nclean subset (self-agreement >= {CLEAN_DICE}, no hard gate): "
          f"{len(clean)} of {len(consistency)} pairs")
    print(f"  volume p0.5-p99.5: {lo:.0f}-{hi:.0f} ml  (paper §3.7: 1385-2238)")

    print(f"\n{'rule':>28} | {'sensitivity':>19} | {'controls':>9} | {'cohort':>7}")
    rules = (("900-2000 ml, edge 0.05", 900.0, 2000.0, 0.05),
             ("1200-2400 ml, edge 0.005", 1200.0, 2400.0, 0.005))
    for label, lo_ml, hi_ml, edge in rules:
        s = score_rule(images, consistency, manifest,
                       min_ml=lo_ml, max_ml=hi_ml, edge_touch=edge)
        print(f"{label:>28} | {s['catastrophes_caught']:>3}/{s['catastrophes_total']:<3}"
              f" = {pct(s['sensitivity']):>8} | {pct(s['control_pairs_touched']):>9}"
              f" | {pct(s['cohort_flagged']):>7}")
    print(f"\ncontrol pairs scored: {s['control_pairs']}; "
          f"catastrophe = min pairwise Dice < {CATASTROPHE_DICE}")


if __name__ == "__main__":
    main()
