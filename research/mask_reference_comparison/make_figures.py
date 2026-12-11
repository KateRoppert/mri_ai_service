"""Визуальное сопоставление масок на ОДНОМ И ТОМ ЖЕ снимке.

Три столбца, как просил владелец: предобработанный нашим пайплайном снимок
без наложений, он же с нашей маской, он же с эталонной. Фон во всех трёх
столбцах один и тот же файл с одним и тем же окном яркости — меняется только
наложение, поэтому глазами сравниваются именно маски, а не картинки.

Три строки — три плоскости. Промах совмещения направленный: один осевой срез
может спрятать расхождение по высоте, и тогда визуал покажет согласие там,
где его нет.

Срез выбирается по центру ОБЪЕДИНЕНИЯ двух масок, а не одной из них: иначе
кадр подыгрывал бы той, по которой выбран.
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
from nibabel.orientations import (aff2axcodes, apply_orientation, axcodes2ornt,
                                  ornt_transform)

_parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument("--run", type=Path, required=True,
                     help="каталог прогона (preprocessed/ и segmentation/)")
_parser.add_argument("--refs", type=Path, required=True,
                     help="каталог эталонных масок, по папке на пациента")
_parser.add_argument("--table", type=Path, required=True,
                     help="CSV от compare.py: отсюда берутся Dice и промах")
_parser.add_argument("--out", type=Path, required=True,
                     help="куда класть PNG")
_parser.add_argument("--subjects", default=None,
                     help="перечислить bids-идентификаторы через запятую "
                          "вместо отбора по полосам промаха")
_args = _parser.parse_args()

RUN, REF, TABLE, OUT = _args.run, _args.refs, _args.table, _args.out
OUT.mkdir(parents=True, exist_ok=True)

OUR_COLOR = (0.15, 0.55, 1.0)      # синий — наша маска
REF_COLOR = (1.0, 0.35, 0.15)      # оранжевый — эталон


def norm(name):
    return re.sub(r"[^A-Za-z0-9]", "", str(name)).upper()


def pick_patients():
    """Пациенты по полосам промаха — или ровно те, что названы явно.

    Отбор по полосам нужен, чтобы картинки покрывали весь разброс: иначе
    визуал покажет только одну сторону, и по нему нельзя будет судить.
    Явный список нужен, когда те же пациенты сравниваются между прогонами.
    """
    rows = [r for r in csv.DictReader(open(TABLE, encoding="utf-8"))
            if int(r["voxels_ours"]) > 500]
    if _args.subjects:
        wanted = {s.strip() for s in _args.subjects.split(",") if s.strip()}
        return [r for r in rows if r["subject"] in wanted
                or r["original_id"] in wanted]
    rows.sort(key=lambda r: float(r["com_shift_mm"]))

    def band(low, high, count):
        inside = [r for r in rows if low <= float(r["com_shift_mm"]) < high]
        if not inside:
            return []
        step = max(1, len(inside) // count)
        return inside[::step][:count]

    return band(0, 3, 2) + band(6, 10, 2) + band(20, 10 ** 6, 1)


def reference_for(subject_original):
    """Эталон пациента. Две раскладки: папка на пациента (частный набор) и
    плоский список файлов с идентификатором в начале имени (UPENN)."""
    key = norm(subject_original)
    for entry in sorted(REF.iterdir()):
        if entry.is_dir():
            if norm(entry.name.replace("sub-", "")) == key:
                masks = list(entry.glob("*.nii.gz"))
                if masks:
                    return masks[0]
        elif entry.name.endswith((".nii", ".nii.gz")):
            stem = entry.name.split(".nii")[0]
            parts = stem.split("_")
            head = parts[0] if len(parts) > 1 and parts[1].isdigit() else stem
            if norm(head) == key:
                return entry
    return None


def background_for(subject):
    """Опорная модальность для ГБМ — t1c: на ней опухоль видна лучше всего."""
    for pattern in (f"{subject}_*_t1c.nii.gz", f"{subject}_*_t1.nii.gz"):
        hits = sorted((RUN / "preprocessed" / subject).rglob(pattern))
        if hits:
            return hits[0]
    return None


def our_mask_for(subject):
    hits = [p for p in (RUN / "segmentation").rglob(f"{subject}_*_segmask.nii.gz")
            if "native" not in p.name]
    return hits[0] if hits else None


def overlay(axis, image_slice, mask_slice, color):
    axis.imshow(np.rot90(image_slice), cmap="gray",
                vmin=WINDOW[0], vmax=WINDOW[1], interpolation="nearest")
    if mask_slice is not None and mask_slice.any():
        tinted = np.zeros((*mask_slice.shape, 4))
        tinted[mask_slice, :3] = color
        tinted[mask_slice, 3] = 0.40          # полупрозрачно: опухоль под маской видна
        axis.imshow(np.rot90(tinted), interpolation="nearest")
        axis.contour(np.rot90(mask_slice).astype(float), levels=[0.5],
                     colors=[color], linewidths=0.9)
    axis.axis("off")


selected = pick_patients()
print(f"выбрано пациентов: {len(selected)}")

for row in selected:
    subject, original = row["subject"], row["original_id"]
    image_path = background_for(subject)
    our_path = our_mask_for(subject)
    ref_path = reference_for(original)
    if not (image_path and our_path and ref_path):
        print(f"  {original}: пропущен (нет файла)")
        continue

    image_img = nib.load(str(image_path))
    our_img = nib.load(str(our_path))
    ref_img = nib.load(str(ref_path))
    image = np.asanyarray(image_img.dataobj).astype(np.float32)
    ours = np.asanyarray(our_img.dataobj) > 0
    reference = np.asanyarray(ref_img.dataobj) > 0

    # Ориентацию эталона приводим по аффинам: два файла набора лежат в LAI.
    source, target = aff2axcodes(ref_img.affine), aff2axcodes(our_img.affine)
    if source != target:
        reference = apply_orientation(
            reference, ornt_transform(axcodes2ornt(source),
                                      axcodes2ornt(target))) > 0

    if image.shape != ours.shape:
        print(f"  {original}: пропущен (снимок {image.shape} против маски {ours.shape})")
        continue

    brain = image[image > 0]
    WINDOW = (float(np.percentile(brain, 1)), float(np.percentile(brain, 99)))

    union = np.logical_or(ours, reference)
    centre = np.array(np.nonzero(union)).mean(axis=1).round().astype(int)

    figure, axes = plt.subplots(3, 3, figsize=(10.5, 10.8))
    planes = (("осевая", 2), ("венечная", 1), ("сагиттальная", 0))
    for r, (plane_name, axis_index) in enumerate(planes):
        index = int(centre[axis_index])
        picker = [slice(None)] * 3
        picker[axis_index] = index
        picker = tuple(picker)
        panels = (
            ("Снимок после предобработки", None, None),
            ("Маска пайплайна", ours[picker], OUR_COLOR),
            ("Эталонная маска", reference[picker], REF_COLOR),
        )
        for c, (title, mask_slice, color) in enumerate(panels):
            overlay(axes[r][c], image[picker], mask_slice, color)
            if r == 0:
                axes[r][c].set_title(title, fontsize=11)
            if c == 0:
                axes[r][c].text(-0.06, 0.5, f"{plane_name}\nсрез {index}",
                                transform=axes[r][c].transAxes, rotation=90,
                                va="center", ha="center", fontsize=9)

    figure.suptitle(
        f"{original}   Dice {float(row['dice']):.3f}   "
        f"промах центров {float(row['com_shift_mm']):.1f} мм   "
        f"объём наш/эталон {int(row['voxels_ours'])/int(row['voxels_ref']):.2f}",
        fontsize=12)
    figure.tight_layout(rect=[0.02, 0, 1, 0.97])
    name = f"{float(row['com_shift_mm']):05.1f}mm_{original}.png"
    figure.savefig(OUT / name, dpi=110)
    plt.close(figure)
    print(f"  {original:<12} Dice {float(row['dice']):.3f}  "
          f"промах {float(row['com_shift_mm']):.1f} мм -> {name}")

print(f"\nготово: {OUT}")
