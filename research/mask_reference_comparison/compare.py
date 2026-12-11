"""Compare pipeline segmentation masks against expert reference masks.

This is the measurement protocol behind ПМИ table 10: mean Dice over a
cohort plus side-by-side pictures for visual inspection. It is a research
tool, not part of the service — production has no need to compare against
reference masks, and nothing here is imported by the pipeline.

Dice alone cannot say WHY two masks disagree: a mask of the right shape in
the wrong place scores as badly as a mask of the wrong shape. The two are
separable, because a translation changes position without changing shape or
volume. So the report prints Dice as measured and Dice after shifting our
mask onto the reference by the difference of their centres of mass. The gap
between them is the part of the disagreement that is a registration miss;
what survives the shift is genuine disagreement about the lesion.

Usage:
    python research/mask_reference_comparison/compare.py \
        --run  /path/to/run_output \
        --refs /path/to/reference_masks \
        --csv  /tmp/table10.csv \
        --figures /tmp/table10_figures --figure-count 12
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.orientations import (aff2axcodes, apply_orientation, axcodes2ornt,
                                  ornt_transform)

# Наша усиливающаяся часть — метка 4 (соглашение BraTS). У эталонов она
# бывает разной, и угадывать нельзя:
#
#   частный набор 363 маски  — метки 1/2/3, усиливающаяся это 3;
#   UPENN, экспертная        — метки 1/2/4, усиливающаяся это 4, как у нас.
#
# Зашитая тройка давала на UPENN ровно ноль: сравнивалась наша метка 4 с
# эталонной меткой, которой в файле нет. Поэтому соответствие выводится из
# самих данных. На Dice по ВСЕЙ опухоли это не влияет: там считается «любой
# ненулевой воксель», и нумерация неважна.
OURS_ENHANCING = 4
_REF_ENHANCING_BY_CONVENTION = (4, 3)


def reference_enhancing_label(ref_labels) -> int:
    """Какая метка в этом эталоне означает усиливающуюся часть."""
    present = set(np.unique(ref_labels).tolist())
    for candidate in _REF_ENHANCING_BY_CONVENTION:
        if candidate in present:
            return candidate
    return _REF_ENHANCING_BY_CONVENTION[-1]


def normalize_id(value) -> str:
    """Strip punctuation and case so `BO-191`, `BO_191` and `bo191` match."""
    return re.sub(r"[^A-Za-z0-9]", "", str(value)).upper()


def dice(a: np.ndarray, b: np.ndarray) -> float:
    total = int(a.sum()) + int(b.sum())
    if total == 0:
        return float("nan")
    return 2 * int(np.logical_and(a, b).sum()) / total


def centre_of_mass(mask: np.ndarray):
    if not mask.any():
        return None
    return np.array(np.nonzero(mask)).mean(axis=1)


def match_orientation(reference, reference_affine, target_affine):
    """Bring the reference array into the target's voxel orientation.

    Comparing two arrays element-wise is only valid when both are stored in
    the same orientation. Equal affines are not enough to assume it: the
    affine is what the producing tool *declares*, and two files can share a
    grid while storing the data along different axis directions.

    Measured on the 363-mask private set (2026-12-01): 279 references are
    ('L','A','S') like ours, and 2 are ('L','A','I') — the Z axis inverted.
    Without this step those two were compared along a flipped axis. Their
    Dice barely moved (0.0023 -> 0.0022 and 0.0000 -> 0.0140) because the
    model had missed those tumours anyway, so the cohort mean changed by
    0.0001 — but a silent axis flip is not something to leave in a
    measurement tool.

    The transform comes from the affines, not from trying flips until the
    score improves: that would be fitting the transform to the metric.
    """
    source_codes = aff2axcodes(reference_affine)
    target_codes = aff2axcodes(target_affine)
    if source_codes == target_codes:
        return reference, False
    transform = ornt_transform(axcodes2ornt(source_codes),
                               axcodes2ornt(target_codes))
    return apply_orientation(reference, transform), True


def collect_references(refs_dir: Path) -> dict:
    """original_id -> reference mask path.

    Two layouts are in use and both are supported, because the sets arrive
    from different sources:

    * one directory per patient holding a single NIfTI — the private set
      (`sub-NSK48/sub-NSK48_MNI152_tumor-mask.nii.gz`);
    * a flat list of files whose name starts with the patient id — the UPENN
      release (`UPENN-GBM-00091_11_segm.nii.gz`), where `_11_segm` is the
      timepoint and suffix, not part of the identifier.

    Guessing the layout from the directory contents, rather than asking for
    it, keeps the caller from having to know which set is which.
    """
    found = {}
    for entry in sorted(refs_dir.iterdir()):
        if entry.is_dir():
            masks = sorted(entry.glob("*.nii.gz")) or sorted(entry.glob("*.nii"))
            if masks:
                found[normalize_id(entry.name.replace("sub-", ""))] = masks[0]
        elif entry.name.endswith((".nii", ".nii.gz")):
            # Отрезаем хвост вида `_11_segm`: идентификатор пациента это всё
            # до первого подчёркивания, за которым идут только цифры.
            stem = entry.name.split(".nii")[0]
            parts = stem.split("_")
            head = parts[0] if len(parts) > 1 and parts[1].isdigit() else stem
            found.setdefault(normalize_id(head), entry)
    return found


def our_masks(run: Path) -> dict:
    """bids subject id -> atlas-space mask path.

    Native-space masks live in the same directory (stage 07 writes them
    alongside) and must be excluded: the reference masks are in atlas space.
    """
    found = {}
    for path in sorted((run / "segmentation").rglob("*_segmask.nii.gz")):
        if "native" in path.name:
            continue
        subject = path.name.split("_")[0]
        found.setdefault(subject, path)
    return found


def compare(run: Path, refs_dir: Path, only: set | None = None):
    mapping_path = run / "bids_organized" / "dataset_mapping.json"
    if not mapping_path.exists():
        sys.exit(f"dataset_mapping.json not found: {mapping_path}")
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    references = collect_references(refs_dir)
    ours_by_subject = our_masks(run)

    rows, skipped = [], []
    for subject, data in mapping["patients"].items():
        original = data.get("original_id") or ""
        key = normalize_id(original)
        if key not in references:
            continue
        if only and subject not in only and key not in only:
            continue
        if subject not in ours_by_subject:
            skipped.append((original, "no mask produced"))
            continue

        our_img = nib.load(str(ours_by_subject[subject]))
        ref_img = nib.load(str(references[key]))
        our_labels = np.asanyarray(our_img.dataobj)
        ref_labels = np.asanyarray(ref_img.dataobj)
        if our_labels.shape != ref_labels.shape:
            skipped.append((original, f"shape {our_labels.shape} vs {ref_labels.shape}"))
            continue

        ref_labels, reoriented = match_orientation(
            ref_labels, ref_img.affine, our_img.affine)

        ours, ref = our_labels > 0, ref_labels > 0
        if not ours.any() or not ref.any():
            skipped.append((original, "empty mask"
                            + (" (ours)" if not ours.any() else " (reference)")))
            continue

        ref_enhancing = reference_enhancing_label(ref_labels)
        co, cr = centre_of_mass(ours), centre_of_mass(ref)
        delta = np.rint(cr - co).astype(int)
        shifted = np.roll(ours, tuple(delta), axis=(0, 1, 2))
        rows.append({
            "original_id": original,
            "subject": subject,
            "dice": dice(ours, ref),
            "dice_shifted": dice(shifted, ref),
            "dice_enhancing": dice(our_labels == OURS_ENHANCING,
                                   ref_labels == ref_enhancing),
            "ref_enhancing_label": ref_enhancing,
            "com_shift_mm": float(np.linalg.norm(cr - co)),
            "voxels_ours": int(ours.sum()),
            "voxels_ref": int(ref.sum()),
            "reoriented": reoriented,
            "our_mask": str(ours_by_subject[subject]),
            "ref_mask": str(references[key]),
        })
    return rows, skipped


def summarize(rows):
    measured = np.array([r["dice"] for r in rows])
    shifted = np.array([r["dice_shifted"] for r in rows])
    shift_mm = np.array([r["com_shift_mm"] for r in rows])

    print(f"\nПар сопоставлено: {len(rows)}")
    print(f"\n{'':<22}{'средний':>9}{'медиана':>10}{'>=0,8':>12}")
    for name, values in (("Dice как есть", measured),
                         ("Dice после сдвига", shifted)):
        share = 100 * (values >= 0.8).mean()
        print(f"{name:<22}{values.mean():>9.4f}{np.median(values):>10.4f}"
              f"{int((values >= 0.8).sum()):>7} ({share:.0f}%)")

    enhancing = np.array([r["dice_enhancing"] for r in rows])
    enhancing = enhancing[~np.isnan(enhancing)]
    if len(enhancing):
        used = sorted({r["ref_enhancing_label"] for r in rows})
        print(f"\nDice по активной части (наша метка {OURS_ENHANCING} против "
              f"эталонной {', '.join(str(v) for v in used)}): "
              f"средний {enhancing.mean():.4f}, "
              f"медиана {np.median(enhancing):.4f}, n={len(enhancing)}")

    print(f"\nСмещение центров масс, мм: медиана {np.median(shift_mm):.1f}, "
          f"квартили {np.percentile(shift_mm, 25):.1f}/"
          f"{np.percentile(shift_mm, 75):.1f}, макс {shift_mm.max():.1f}")

    print("\n=== по полосам смещения")
    print(f"{'полоса':<14}{'пар':>5}{'Dice':>9}{'после сдвига':>15}")
    for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 20), (20, 10**6)):
        band = (shift_mm >= lo) & (shift_mm < hi)
        if not band.any():
            continue
        label = f"{lo}-{hi} мм" if hi < 10**6 else f">{lo} мм"
        print(f"{label:<14}{int(band.sum()):>5}{measured[band].mean():>9.3f}"
              f"{shifted[band].mean():>15.3f}")


def write_figures(rows, out_dir: Path, count: int):
    """Axial triptychs: reference, ours, overlap — for visual inspection.

    The slice shown is the one where the reference mask is largest, so the
    picture is of the lesion rather than of its edge. Cases are ordered by
    Dice so the worst and the best are both represented.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: r["dice"])
    if count and count < len(ordered):
        picked = [ordered[round(i * (len(ordered) - 1) / (count - 1))]
                  for i in range(count)]
    else:
        picked = ordered

    for row in picked:
        ours = np.asanyarray(nib.load(row["our_mask"]).dataobj) > 0
        ref = np.asanyarray(nib.load(row["ref_mask"]).dataobj) > 0
        z = int(np.argmax(ref.sum(axis=(0, 1))))

        figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
        panels = (("Эталон", ref[:, :, z], "Reds"),
                  ("Наша маска", ours[:, :, z], "Blues"),
                  ("Пересечение", np.logical_and(ours, ref)[:, :, z], "Greens"))
        for axis, (title, data, cmap) in zip(axes, panels):
            axis.imshow(np.rot90(data), cmap=cmap, vmin=0, vmax=1,
                        interpolation="nearest")
            axis.set_title(title, fontsize=10)
            axis.axis("off")
        figure.suptitle(
            f"{row['original_id']}   Dice {row['dice']:.3f}   "
            f"промах центров {row['com_shift_mm']:.1f} мм   срез z={z}",
            fontsize=11)
        figure.tight_layout()
        figure.savefig(out_dir / f"{row['original_id']}_dice{row['dice']:.3f}.png",
                       dpi=110)
        plt.close(figure)
    print(f"\nкартинок записано: {len(picked)} -> {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True,
                        help="pipeline output dir (holds segmentation/ and bids_organized/)")
    parser.add_argument("--refs", type=Path, required=True,
                        help="reference masks dir, one subdirectory per patient")
    parser.add_argument("--subjects", default=None,
                        help="limit to these patients: comma-separated bids ids "
                             "or original ids, or a path to a file with one per line")
    parser.add_argument("--csv", type=Path, default=None,
                        help="write the per-patient table here")
    parser.add_argument("--figures", type=Path, default=None,
                        help="write comparison pictures here")
    parser.add_argument("--figure-count", type=int, default=12,
                        help="how many cases to draw, spread across the Dice range")
    args = parser.parse_args()

    only = None
    if args.subjects:
        candidate = Path(args.subjects)
        raw = (candidate.read_text(encoding="utf-8").split()
               if candidate.exists() else args.subjects.split(","))
        # Принимаем и bids-идентификаторы (sub-254), и исходные (BO-191):
        # в выборку субъекты попадают из разных источников.
        only = {item.strip() for item in raw if item.strip()}
        only |= {normalize_id(item) for item in only}
    rows, skipped = compare(args.run, args.refs, only)
    if not rows:
        sys.exit("нет сопоставимых пар — проверьте --run и --refs")
    summarize(rows)

    if skipped:
        print(f"\n=== пропущено: {len(skipped)}")
        for original, reason in skipped:
            print(f"  {original:<14} {reason}")

    if args.csv:
        fields = ["original_id", "subject", "dice", "dice_shifted",
                  "dice_enhancing", "com_shift_mm", "voxels_ours", "voxels_ref",
                  "reoriented"]
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda r: r["dice"]))
        print(f"\nтаблица: {args.csv}")

    if args.figures:
        write_figures(rows, args.figures, args.figure_count)


if __name__ == "__main__":
    main()
