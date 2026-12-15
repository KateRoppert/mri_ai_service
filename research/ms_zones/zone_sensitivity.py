#!/usr/bin/env python3
"""Насколько устойчива классификация очага РС по зонам McDonald.

Зона определяется касанием очага к маске зоны, взятой из атласа в
стандартном пространстве и расширенной на `dilation_voxels`. Расширение —
это допуск на ошибку совмещения, и как всякий допуск оно принимает решения:
очаг в полосе между «касается» и «не касается» получает зону от значения
параметра, а не от анатомии.

Зоны идут в критерии McDonald 2017 для диссеминации в пространстве, поэтому
вопрос не косметический.

Замер отвечает на три вопроса:

1. **Сколько очагов в полосе решения.** Расстояние до каждой зоны: сколько
   касаются, сколько лежат в пределах нескольких миллиметров.
2. **Как счёт зон зависит от допуска.** Развёртка по `dilation_voxels`.
3. **Какова остаточная ошибка совмещения.** Расстояние между поверхностью
   мозга пациента и поверхностью шаблона — величина, которой допуск и
   должен соответствовать. Жёсткая регистрация даёт около 6 мм, аффинная
   около 1 мм, а боевой допуск равен одному вокселю.

Читает готовые выходы пайплайна. Ни GPU, ни предобработки не нужно.

    source venv/bin/activate
    python research/ms_zones/zone_sensitivity.py --run demo_workspace/P000063
"""
import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml
from scipy.ndimage import binary_erosion, distance_transform_edt

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from atlas_resample import resample_to_grid  # noqa: E402
from lesion_stats import compute_lesion_stats  # noqa: E402
from ms_localization import MSZoneAnalyzer  # noqa: E402

#: Значения допуска для развёртки. 1 — боевое.
DILATIONS = (0, 1, 2, 3, 5)


def zone_atlases(template: str = "MNI152_FSL") -> dict:
    """Пути к атласам зон. Кора переиспользуется из лобарного конфига."""
    zones = yaml.safe_load(
        (REPO / "configs" / "ms_zones_config.yaml").read_text(encoding="utf-8"))
    lobar = yaml.safe_load(
        (REPO / "configs" / "lobar_atlas_config.yaml").read_text(encoding="utf-8"))
    return {
        "кора": REPO / lobar["templates"][template]["file"],
        "желудочки": REPO / zones["templates"][template]["ventricle_atlas"],
        "инфратенториальная": REPO / zones["templates"][template]["infratentorial_atlas"],
    }


def distance_to_zones(mask_path: Path, atlases: dict) -> dict:
    """{зона: массив расстояний от каждого очага до зоны, мм}."""
    img = nib.load(str(mask_path))
    spacing = np.abs(np.diag(img.affine[:3, :3]))
    _stats, labeled, _affine, kept = compute_lesion_stats(mask_path)

    result = {}
    for name, path in atlases.items():
        zone = resample_to_grid(path, img.affine, img.shape[:3])
        if zone is None:
            continue
        distance = distance_transform_edt(~(zone > 0), sampling=spacing)
        result[name] = np.array(
            [float(distance[labeled == label].min()) for label in sorted(kept)])
    return result


def zone_counts_by_dilation(mask_path: Path, atlases: dict,
                            dilations=DILATIONS) -> dict:
    """{допуск: {зона: число очагов}} — развёртка по параметру."""
    counts = {}
    for dilation in dilations:
        analyzer = MSZoneAnalyzer(
            atlases["желудочки"], atlases["кора"],
            atlases["инфратенториальная"], dilation_voxels=dilation)
        report = analyzer.analyze_mask(mask_path)
        if report is None:
            continue
        counts[dilation] = {
            zone: data["lesion_count"]
            for zone, data in report["zones"].items()
            if isinstance(data, dict) and "lesion_count" in data
        }
    return counts


def surface_mismatch_mm(preprocessed_path: Path, template_mask_path: Path) -> dict:
    """Расстояние от поверхности мозга пациента до поверхности шаблона.

    Это и есть остаточная ошибка совмещения на том уровне, где живёт кора, —
    величина, которой допуск обязан соответствовать. Считать надо до
    ПОВЕРХНОСТИ, а не до объёма: мозг пациента при жёсткой регистрации лежит
    целиком внутри шаблона, и расстояние до объёма везде нулевое.
    """
    template = np.asarray(nib.load(str(template_mask_path)).dataobj) > 0
    surface = template & ~binary_erosion(template)
    distance = distance_transform_edt(~surface)

    brain = np.asarray(nib.load(str(preprocessed_path)).dataobj) > 0
    gaps = distance[brain & ~binary_erosion(brain)]
    return {
        "median": float(np.median(gaps)),
        "p75": float(np.percentile(gaps, 75)),
        "p90": float(np.percentile(gaps, 90)),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True,
                        help="каталог прогона пайплайна")
    parser.add_argument("--template", default="MNI152_FSL")
    args = parser.parse_args(argv)

    atlases = zone_atlases(args.template)
    masks = sorted(p for p in args.run.rglob("*multiple_sclerosis/*_segmask.nii.gz")
                   if "_native_" not in p.name and "_labels" not in p.name)
    if not masks:
        print(f"Масок РС под {args.run} не найдено.")
        return 1

    for mask in masks:
        session = next((p for p in mask.parts if p.startswith("ses-")), mask.name)
        print(f"=== {args.run.name} {session} ===")

        distances = distance_to_zones(mask, atlases)
        total = len(next(iter(distances.values()))) if distances else 0
        print(f"  очагов: {total}")
        print(f"  {'зона':<22}{'медиана, мм':>13}{'касаются':>10}{'в 0-3 мм':>10}")
        for name, gaps in distances.items():
            touching = int((gaps == 0).sum())
            band = int(((gaps > 0) & (gaps <= 3)).sum())
            print(f"  {name:<22}{np.median(gaps):>13.1f}{touching:>10}{band:>10}")

        print(f"\n  развёртка по допуску (боевое значение 1):")
        counts = zone_counts_by_dilation(mask, atlases)
        zones = sorted({z for c in counts.values() for z in c})
        print("  " + "допуск".ljust(8) + "".join(z[:12].rjust(14) for z in zones))
        for dilation, per_zone in counts.items():
            row = "".join(str(per_zone.get(z, 0)).rjust(14) for z in zones)
            print(f"  {str(dilation).ljust(8)}{row}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
