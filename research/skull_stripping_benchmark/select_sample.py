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
import re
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
    """
    relative: str
    lesion_type: str
    depth: int
    exclude: FrozenSet[str] = frozenset()
    # Set for a cohort that ships NIfTI instead of DICOM: names the table of
    # real slice thicknesses, beside this script, that the stratum comes from.
    thickness_table: Optional[str] = None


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
    # Two identical copies of the public cohort exist, `from_dropbox/UPENN`
    # and `from_dropbox/dicom/UPENN` — same 207 subjects, 13 GB each. The arm
    # reads the first; the clinical arm below must skip the second.
    "UPENN-GBM": Arm("from_dropbox/UPENN", "glioblastoma", 1),
    "clinical-GBM": Arm("from_dropbox/dicom", "glioblastoma", 2,
                        exclude=frozenset({"UPENN"})),
    "MosMed-MS": Arm("MosMed_Sclerosis/SCLEROSIS21_172/SCLEROSIS21_172",
                     "multiple_sclerosis", 1),
    "clinical-MS": Arm("SibBMS/MS", "multiple_sclerosis", 1),
    # Fifth arm, added 2026-12-25 (Kate): the open MS side is covered twice,
    # because neither cohort covers it alone. MosMed carries the 2D/3D tag but
    # no series description; MS60 is full-head NIfTI with no such tag at all.
    "MS60": Arm("brain_fm/MS60/data", "multiple_sclerosis", 1,
                thickness_table="ms60_slice_thickness.csv"),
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


def _detector():
    """`scripts/01_reorganize_folders.py` by path: its name is not importable.

    Imported lazily so the pure functions above stay testable without pydicom
    or the stage's own imports.
    """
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
    return module.ModalityDetector(logging.getLogger("select_sample"))


def _series_dirs(subject_dir: Path):
    """Directories that directly contain files — one per DICOM series."""
    for path in sorted(subject_dir.rglob("*")):
        if path.is_dir() and any(child.is_file() for child in path.iterdir()):
            yield path


def subject_acquisition(subject_dir: Path, reference_modality: str,
                        detector) -> Tuple[Optional[str], Optional[str]]:
    """(kind, series name) for the subject's reference modality."""
    import pydicom

    for series in _series_dirs(subject_dir):
        modality, _reason, tech = detector.detect_modality(series)
        if modality != reference_modality:
            continue
        for child in sorted(series.iterdir()):
            if not child.is_file():
                continue
            try:
                ds = pydicom.dcmread(str(child), stop_before_pixels=True)
            except Exception:
                continue
            kind = classify_acquisition(
                ds.get("MRAcquisitionType"),
                tech.get("slice_thickness_mm") or ds.get("SliceThickness"),
            )
            return kind, series.name
    return None, None


# MS60 names its volumes `<n>-T1.nii`, `<n>-T2.nii`, `<n>-Flair.nii` and its
# lesion masks `<n>-LesionSeg-T1.nii`. The mask answers a `*-T1.nii` glob and
# sorts *before* the scan ("1-L" < "1-T"), so the name is matched whole rather
# than globbed — a mask shares the scan's grid and header, and nothing
# downstream would look wrong if one were handed back.
NIFTI_MODALITY_SUFFIX = {"t1": "T1", "t2": "T2", "t2fl": "Flair"}


def load_thickness_table(path: Path) -> Dict[str, float]:
    """subject -> slice thickness in mm; `#` lines carry provenance, not data."""
    with open(path, encoding="utf-8") as handle:
        rows = (line for line in handle if not line.startswith("#"))
        return {row["subject"]: float(row["t1_slice_thickness_mm"])
                for row in csv.DictReader(rows)}


def subject_acquisition_nifti(subject_dir: Path,
                              thickness_by_subject: Dict[str, float],
                              reference_modality: str = "t1",
                              ) -> Tuple[Optional[str], Optional[str]]:
    """(kind, file name) for a cohort that ships NIfTI instead of DICOM.

    Neither DICOM signal survives the conversion: NIfTI has no
    `MRAcquisitionType` at all, and MS60's headers claim 1.0 mm over 18-32
    slices, which would read as 3D for a cohort that is entirely 2D. The
    thickness therefore comes from the authors' table, and a subject absent
    from it stays unclassified rather than taking a default.
    """
    try:
        suffix = NIFTI_MODALITY_SUFFIX[reference_modality]
    except KeyError:
        raise ValueError(
            f"нет соответствия имени файла для модальности {reference_modality!r}"
        ) from None

    thickness = thickness_by_subject.get(subject_dir.name)
    if thickness is None:
        return None, None

    pattern = re.compile(rf"\d+-{suffix}\.nii(\.gz)?")
    scan = next((path for path in sorted(subject_dir.iterdir())
                 if path.is_file() and pattern.fullmatch(path.name)), None)
    if scan is None:
        return None, None
    return classify_acquisition(None, thickness), scan.name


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
           exclude: FrozenSet[str] = frozenset(),
           thickness_table: Optional[str] = None) -> Dict[str, Optional[str]]:
    subjects = subject_dirs(dataset_dir, depth, exclude)
    reference = REFERENCE_MODALITY[lesion_type]
    table = (load_thickness_table(Path(__file__).resolve().parent / thickness_table)
             if thickness_table else None)
    labels: Dict[str, Optional[str]] = {}
    for subject in subjects:
        if table is not None:
            kind, series = subject_acquisition_nifti(subject, table, reference)
        else:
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
                        arm.exclude, arm.thickness_table)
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
