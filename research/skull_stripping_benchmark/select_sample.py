#!/usr/bin/env python3
"""Choose the benchmark's subject sample: stratified by acquisition kind.

Paper §3.1 promises 20-30 subjects per dataset, stratified, split 20 %
validation / 80 % test at subject level. Kate chose the stratum on 2026-12-21:
**2D versus 3D acquisition**, because that is the axis along which the tools
actually diverge — a thin 2D slab is badly conditioned for registration to a
1 mm atlas, and on one such session the transform differed by up to 29 mm
between runs while two runs' masks agreed at Dice 0.31 (KI-062).

The sample is drawn here, with a seed, so §4 can be read against a selection
anyone can re-derive. The manifest is written outside the repository (clinical
subject identifiers), the way the rest of this benchmark's data is kept.

The acquisition kind recorded is that of the **reference modality** — t1c for
glioblastoma, t1 for multiple sclerosis — because that is the volume stage 05
strips and registers; the other modalities inherit its mask. A subject can hold
a 2D FLAIR beside a 3D T1, so "the subject's acquisition kind" is only
meaningful once it names a series.

Usage:
    python select_sample.py --datasets-root /home/ubuntu/mri_ai_service/data \\
        --out /home/ubuntu/ss_experiment/sample --size 24 --seed 20261221
"""
from __future__ import annotations

import argparse
import csv
import logging
import random
from pathlib import Path
from typing import Dict, FrozenSet, List, NamedTuple, Optional, Tuple

# A slice this thick is a 2D slab whatever the console called it. Only used
# when the scanner left MRAcquisitionType empty, which happens on some Philips
# series (SibBMS P000067, 5 mm, the KI-062 case).
ACQ_2D_MIN_THICKNESS_MM = 3.0

# Dataset -> (directory under --datasets-root, lesion type, depth of subject
# directories below it). The layouts genuinely differ, so the depth is stated
# rather than guessed: UPENN nests its subjects under `dicom/`, the private
# cohorts group them by two-letter prefix.
class Arm(NamedTuple):
    """One row of paper §3.1: where its subjects live and how they are nested.

    `exclude` names first-level directories to skip, which is not a nicety:
    the clinical delivery has the public UPENN cohort filed inside it.

    `extra_roots` is for an arm that physically lives in more than one place,
    each entry a `(relative path, depth)` pair. The clinical glioblastoma arm
    is one: 85 KA subjects sit in the shared delivery at depth 2, and
    KA117-KA152 sit beside it at depth 1, because `from_dropbox` belongs to
    `root:storage` and the group has no write bit. The depth travels with its
    own root rather than in a second parallel tuple — a root added without its
    depth would otherwise take the wrong one silently, and a cohort that comes
    out short reads as success.
    """
    relative: str
    lesion_type: str
    depth: int
    exclude: FrozenSet[str] = frozenset()
    extra_roots: Tuple[Tuple[str, int], ...] = ()


DATASETS = {
    "UPENN-GBM": Arm("UPENN-GBM/dicom", "glioblastoma", 1),
    "clinical-GBM": Arm("clinical_dicom", "glioblastoma", 2),
    "MosMed-MS": Arm("MosMed", "multiple_sclerosis", 1),
    "clinical-MS": Arm("SibBMS", "multiple_sclerosis", 1),
}

# The cohorts themselves, on barguzin's ceph mount. `from_dropbox` is the
# single source: `Med_test/test500` beside it is a farm of 549 symlinks into
# it, holding no data of its own, and the laptop's `clinical_dicom` and
# `dropbox_33` are two slices of this one delivery (BA+BO+FO and KA).
# Depth 2 for the clinical arm because the delivery groups subjects by the
# two-letter family directory; everything else lists subjects directly.
DATASETS_FULL = {
    # The whole public cohort, 630 subjects, as downloaded from TCIA. Two
    # partial copies of 207 also sit on the machine (`from_dropbox/UPENN` and
    # `from_dropbox/dicom/UPENN`, identical, 13 GB each); every survey up to
    # 2026-12-28 read one of them while the full download was already there.
    # The full copy is richer per subject — 1501 files against 508 on
    # UPENN-GBM-00022, since it keeps spectroscopy and perfusion series that
    # `sequence_exclude` drops — and it covers all 247 subjects of the
    # external metrics table, which the working copy did not. Sessions are
    # named `MM-DD-YYYY-...`, which `parse_date_from_series_name` handles.
    "UPENN-GBM": Arm("nbia/nbia/manifest-1669766397961/UPENN-GBM",
                     "glioblastoma", 1),
    # The clinical delivery, plus the 33 subjects that lived only on the
    # laptop until 2026-12-29. They sit beside the delivery rather than inside
    # it because `from_dropbox` belongs to `root:storage` with no group write
    # bit; the arm therefore reads two roots at two depths.
    "clinical-GBM": Arm("from_dropbox/dicom", "glioblastoma", 2,
                        exclude=frozenset({"UPENN"}),
                        extra_roots=(("Med_test/KA_117_152", 1),)),
    "MosMed-MS": Arm("MosMed_Sclerosis/SCLEROSIS21_172/SCLEROSIS21_172",
                     "multiple_sclerosis", 1),
    "clinical-MS": Arm("SibBMS/MS", "multiple_sclerosis", 1),
    # MS60 (`brain_fm/MS60/data`, 60 subjects) was an arm here for part of
    # 2026-12-25 and is deliberately absent: it ships no spatial geometry —
    # qform_code and sform_code are 0 on every volume — and the in-plane voxel
    # size is documented nowhere, across 20 contributing centres. See the
    # layout test for the full reasoning, and §3.1 of the paper, where it is
    # listed beside MSLesSeg and Shifts as examined and not usable.
}

# "dry-run" is this laptop's partial copies — the 2026-12-21 draw, kept so it
# stays re-derivable. "full" is the real cohorts. Default is "full": a sample
# drawn from four UPENN subjects is not the paper's sample.
LAYOUTS = {"dry-run": DATASETS, "full": DATASETS_FULL}


def resolve_layout(layout: str, only=None) -> Dict[str, Arm]:
    """The arms to survey, refusing a name that is not in the layout.

    `survey()` skips a missing directory with a printed line, so a mistyped arm
    would otherwise cost a full walk over ceph and end with a manifest short of
    one dataset — the kind of failure that reads as success.
    """
    try:
        arms = LAYOUTS[layout]
    except KeyError:
        raise ValueError(
            f"неизвестная раскладка {layout!r}; есть: {', '.join(sorted(LAYOUTS))}"
        ) from None
    if not only:
        return dict(arms)
    unknown = [name for name in only if name not in arms]
    if unknown:
        raise ValueError(
            f"нет такой руки в раскладке {layout!r}: {', '.join(unknown)}; "
            f"есть: {', '.join(arms)}"
        )
    return {name: arms[name] for name in only}
REFERENCE_MODALITY = {"glioblastoma": "t1c", "multiple_sclerosis": "t1"}


def classify_acquisition(acquisition_type: Optional[str],
                         slice_thickness_mm: Optional[float]) -> Optional[str]:
    """"2D", "3D", or None when neither the tag nor the geometry says.

    The scanner's own MRAcquisitionType (0018,0023) wins; thickness is the
    fallback. None is returned rather than a guess — an unclassified subject is
    excluded from the draw instead of being quietly filed under one kind.
    """
    text = (acquisition_type or "").strip().upper()
    if text in ("2D", "3D"):
        return text
    if slice_thickness_mm is None:
        return None
    return "2D" if float(slice_thickness_mm) >= ACQ_2D_MIN_THICKNESS_MM else "3D"


def stratified_sample(labels: Dict[str, Optional[str]], size: int,
                      seed: int) -> Dict[str, str]:
    """Pick `size` subjects, as evenly across the kinds as the data allows.

    A stratum thinner than its share is taken whole and the remainder is topped
    up from the others: refusing to fill the quota would silently shrink the
    sample, and §3.1 promises a size.
    """
    pools: Dict[str, list] = {}
    for subject, kind in sorted(labels.items()):
        if kind in ("2D", "3D"):
            pools.setdefault(kind, []).append(subject)

    rng = random.Random(seed)
    picked: Dict[str, str] = {}
    kinds = sorted(pools)
    remaining = size
    for i, kind in enumerate(kinds):
        share = remaining // (len(kinds) - i)
        chosen = rng.sample(pools[kind], min(share, len(pools[kind])))
        picked.update({s: kind for s in chosen})
        taken = set(chosen)
        pools[kind] = [s for s in pools[kind] if s not in taken]
        remaining -= len(chosen)

    leftovers = sorted((s, k) for k, pool in pools.items() for s in pool)
    rng.shuffle(leftovers)
    for subject, kind in leftovers[:max(remaining, 0)]:
        picked[subject] = kind
    return picked


def split_validation(picked: Dict[str, str], fraction: float,
                     seed: int) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Split at subject level, keeping each kind represented in validation.

    An empty sample splits into two empty halves rather than raising: a dataset
    whose subjects could not be classified must not discard the datasets already
    surveyed before it.
    """
    if not picked:
        return {}, {}
    rng = random.Random(seed)
    pools: Dict[str, list] = {}
    for subject, kind in sorted(picked.items()):
        pools.setdefault(kind, []).append(subject)

    validation: Dict[str, str] = {}
    for kind, pool in sorted(pools.items()):
        n = round(fraction * len(pool))
        validation.update({s: kind for s in rng.sample(pool, min(n, len(pool)))})
    if not validation:
        # Rounding wiped it out on a tiny sample. One subject still beats none:
        # the validation split is what parameter tuning reads.
        largest = max(sorted(pools), key=lambda k: len(pools[k]))
        validation[rng.choice(pools[largest])] = largest

    test = {s: k for s, k in picked.items() if s not in validation}
    return validation, test


_STAGE01 = None


def _stage01():
    """`scripts/01_reorganize_folders.py` by path: its name is not importable.

    Imported lazily so the pure functions above stay testable without pydicom
    or the stage's own imports, and kept because the survey needs two things
    out of this module that must never drift apart: the per-series
    `ModalityDetector`, and the session-level `promote_unmarked_postcontrast`
    which is part of the same classification but cannot be decided one series
    at a time (KI-101).
    """
    global _STAGE01
    if _STAGE01 is not None:
        return _STAGE01

    import importlib.util
    import sys

    root = Path(__file__).resolve().parents[2]
    # BOTH paths are needed, because the stage's own imports are inconsistent:
    # `01_reorganize_folders.py` does `from scripts.performance_monitor import
    # ...` (needs the repository root), while `scripts/metadata_extractor.py`,
    # which it imports in turn, does a bare `from performance_monitor import
    # ...` (needs `scripts/` itself). Dropping either one fails at a different
    # line of the same chain. Done here rather than through PYTHONPATH because
    # this script runs under `python -I`, which ignores it.
    for entry in (root, root / "scripts"):
        if str(entry) not in sys.path:
            sys.path.insert(0, str(entry))
    path = root / "scripts" / "01_reorganize_folders.py"
    spec = importlib.util.spec_from_file_location("_reorganize_for_sampling", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _STAGE01 = module
    return module


def _detector():
    """Stage 01's detector, configured the way stage 01 configures it.

    `scoring_config` is not optional in practice: it carries the anatomy and
    sequence exclusions (spine, cervical, pituitary, orbit, neck; diffusion,
    perfusion), and multiple sclerosis studies routinely image head and spine
    in one go. A survey that omits it leaves a cervical T1 eligible to become
    the series a subject is labelled by — and then reports that subject's
    acquisition kind from a spine slab.

    `lesion_type` is deliberately left unset: one detector serves all four
    arms, and the argument only selects a DICOM `Modality` tag map used for
    non-MRI work.
    """
    module = _stage01()
    from utils.config_loader import load_series_scoring_config

    return module.ModalityDetector(
        logging.getLogger("select_sample"),
        scoring_config=load_series_scoring_config(),
    )


def _session_date(series: Path, subject_dir: Path, scanner) -> str:
    """The series' session date, resolved in the order stage 01 resolves it.

    A dated ancestor folder first (UPENN names sessions `MM-DD-YYYY-...`,
    the clinical archives `YYYY-MM-DD`), then the series folder's own name,
    then the DICOM tags.

    `""` when nothing carries a date. Stage 01 drops such a series outright;
    the survey keeps it, grouped with the other undated ones, so that wiring
    the session-level rule in changes the subject pool for that reason only.
    """
    ancestors = [p for p in series.parents
                 if p == subject_dir or subject_dir in p.parents]
    for name in [p.name for p in ancestors] + [series.name]:
        date = scanner.parse_date_from_series_name(name)
        if date:
            return date
    return scanner.parse_date_from_dicom(series) or ""


def _series_dirs(subject_dir: Path):
    """Directories that directly contain files — one per DICOM series."""
    for path in sorted(subject_dir.rglob("*")):
        if path.is_dir() and any(child.is_file() for child in path.iterdir()):
            yield path


def subject_acquisition(subject_dir: Path, reference_modality: str,
                        detector) -> Tuple[Optional[str], Optional[str]]:
    """(kind, series name) for the subject's reference modality.

    Every series of the subject is classified before any one of them is
    chosen, because since KI-101 the modality is not a per-series answer: a
    post-contrast T1 carrying no marker is recognised only by comparing one
    session's T1 series against each other, and t1c is glioblastoma's
    reference modality. That costs a full walk where the previous version
    could stop at the first match — the price of asking the question the
    pipeline asks. Twenty-two of 342 clinical subjects were counted as
    unresolved for want of it.

    Series are grouped by session date before the rule is applied, the way
    `SessionGrouper.group_by_date` groups them: two single-T1 studies months
    apart otherwise look exactly like a pre/post pair.
    """
    import pydicom

    stage01 = _stage01()
    classified = []
    for series in _series_dirs(subject_dir):
        modality, _reason, tech = detector.detect_modality(series)
        if not modality:
            continue
        classified.append(stage01.SeriesInfo(
            original_path=series,
            patient_id=subject_dir.name,
            date=_session_date(series, subject_dir, stage01.DatasetScanner),
            modality=modality,
            slice_thickness_mm=tech.get("slice_thickness_mm"),
            series_time=tech.get("series_time"),
        ))

    sessions: Dict[str, List] = {}
    for info in classified:
        sessions.setdefault(info.date, []).append(info)
    for session in sessions.values():
        # Rewrites `modality` in place, on the very objects `classified` holds.
        stage01.promote_unmarked_postcontrast(session)

    for info in classified:
        if info.modality != reference_modality:
            continue
        for child in sorted(info.original_path.iterdir()):
            if not child.is_file():
                continue
            try:
                ds = pydicom.dcmread(str(child), stop_before_pixels=True)
            except Exception:
                continue
            kind = classify_acquisition(
                ds.get("MRAcquisitionType"),
                info.slice_thickness_mm or ds.get("SliceThickness"),
            )
            return kind, info.original_path.name
    return None, None


def subject_dirs(dataset_dir: Path, depth: int,
                 exclude: FrozenSet[str] = frozenset()) -> List[Path]:
    """Subject directories `depth` levels down, minus the excluded families.

    Loose files beside the families — the delivery ships `missed_data.docx`
    and friends — are not subjects and are dropped here rather than failing
    later on a DICOM read.
    """
    found = []
    for path in sorted(dataset_dir.glob("/".join(["*"] * depth))):
        if not path.is_dir():
            continue
        if path.relative_to(dataset_dir).parts[0] in exclude:
            continue
        found.append(path)
    return found


def survey(dataset_dir: Path, lesion_type: str, depth: int, detector,
           exclude: FrozenSet[str] = frozenset()) -> Dict[str, Optional[str]]:
    subjects = subject_dirs(dataset_dir, depth, exclude)
    reference = REFERENCE_MODALITY[lesion_type]
    labels: Dict[str, Optional[str]] = {}
    for subject in subjects:
        kind, series = subject_acquisition(subject, reference, detector)
        labels[subject.name] = kind
        print(f"  {subject.name}: {kind or 'не определён'}"
              f"{f' ({series})' if series else ''}", flush=True)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=24, help="subjects per dataset (§3.1: 20-30)")
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--layout", default="full", choices=sorted(LAYOUTS),
                        help="Which machine's cohort paths to use")
    parser.add_argument("--only", default=None,
                        help="Comma-separated arm names to survey (default: all)")
    args = parser.parse_args()

    only = [name.strip() for name in args.only.split(",")] if args.only else None
    try:
        arms = resolve_layout(args.layout, only)
    except ValueError as exc:
        parser.error(str(exc))

    detector = _detector()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, arm in arms.items():
        directory = args.datasets_root / arm.relative
        if not directory.is_dir():
            print(f"### {name}: {directory} отсутствует — пропуск")
            continue
        print(f"### {name} ({arm.lesion_type}, reference "
              f"{REFERENCE_MODALITY[arm.lesion_type]})")
        labels = survey(directory, arm.lesion_type, arm.depth, detector,
                        arm.exclude)
        picked = stratified_sample(labels, args.size, args.seed)
        validation, test = split_validation(picked, args.validation_fraction, args.seed)
        for subject, kind in sorted(picked.items()):
            rows.append({
                "dataset": name, "lesion_type": arm.lesion_type,
                "subject_id": subject,
                "acquisition": kind,
                "split": "validation" if subject in validation else "test",
            })
        counts = {k: list(picked.values()).count(k) for k in ("2D", "3D")}
        unresolved = sum(1 for kind in labels.values() if kind is None)
        print(f"  -> отобрано {len(picked)} из {len(labels)}: "
              f"2D {counts['2D']}, 3D {counts['3D']}; "
              f"валидация {len(validation)}, тест {len(test)}"
              f"{f'; не определено {unresolved}' if unresolved else ''}")
        if not picked:
            print(f"  !! {name}: ни один субъект не классифицирован — "
                  f"датасет в манифест не попадёт")

    dest = args.out / "sample_manifest.csv"
    with dest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["dataset", "lesion_type",
                                                "subject_id", "acquisition", "split"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nМанифест: {dest} ({len(rows)} строк, seed={args.seed})")


if __name__ == "__main__":
    main()
