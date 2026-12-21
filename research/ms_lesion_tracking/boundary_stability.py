#!/usr/bin/env python3
"""Насколько воспроизводима ГРАНИЦА очага РС между сессиями.

Вопрос возник из наблюдения врача: визуально очаги между сессиями
неразличимы, а отчёт динамики помечает изменившимися почти все. Сопоставление
при этом чистое — значит расхождение уже в масках, а не в их сравнении.

Замер отвечает на три вопроса по каждой сопоставленной паре очагов:

1. **Насколько совпадают.** Dice двух масок одного и того же очага. Это и есть
   шум метода: вердикт об изменении объёма осмыслен только НАД ним.
2. **Это сдвиг или перерисованная граница.** Если пересечение равно меньшему
   из объёмов, меньший очаг целиком лежит внутри большего — границу обвели
   иначе, очаг не сместился. Вложенность считается долей:
   `пересечение / min(V1, V2)`, единица = полная вложенность.
3. **Что дал бы другой порог.** Сколько пар пересекают относительные 25%
   (единственное, что сейчас ограничивает) и сколько пересекли бы абсолютный
   порог в 30 мм³ — прежний порог сервиса. На атласной сетке 1 мм порог
   апстрима в 3 мм³ равен трём вокселям и не ограничивает ничего.

Читает готовые выходы пайплайна, GPU и предобработка не нужны.

    source venv/bin/activate
    python research/ms_lesion_tracking/boundary_stability.py
    python research/ms_lesion_tracking/boundary_stability.py --data-root <...>
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "backend"))

from compare_methods import DEFAULT_DATA_ROOT, discover_ms_sessions  # noqa: E402
from lesion_tracks import build_tracks, load_component_map  # noqa: E402
from vendor.ms_lesion_tracking.lesion_tracking import MatchConfig  # noqa: E402

#: Прежний абсолютный порог сервиса, мм³ (configs/ms_longitudinal_config.yaml:
#: growth_threshold_absolute_cm3 = 0.03). Для сравнения с апстримными 3 мм³.
PREVIOUS_ABSOLUTE_FLOOR_MM3 = 30.0


def matched_pairs(subject: str, sessions, config=None, min_volume=5.0):
    """Сопоставленные пары очагов с метриками совпадения границы.

    Возвращает список словарей: сессии, номера очагов, объёмы, Dice,
    вложенность и относительное изменение.
    """
    config = config or MatchConfig()
    tracks = build_tracks(subject, sessions, config=config,
                         min_lesion_volume_mm3=min_volume)

    maps = {}
    voxel_mm3 = None
    for session_id, path in sessions:
        component_map, zooms = load_component_map(path, min_volume)
        maps[session_id] = component_map
        voxel_mm3 = float(np.prod(zooms))

    rows = []
    for track in tracks["tracks"]:
        points = [p for p in track["points"] if p["component_id"] is not None]
        for before, after in zip(points[:-1], points[1:]):
            mask_a = maps[before["session_id"]] == before["component_id"]
            mask_b = maps[after["session_id"]] == after["component_id"]
            voxels_a, voxels_b = int(mask_a.sum()), int(mask_b.sum())
            intersection = int((mask_a & mask_b).sum())
            volume_a = voxels_a * voxel_mm3
            volume_b = voxels_b * voxel_mm3
            rows.append({
                "track_id": track["track_id"],
                "from_session": before["session_id"],
                "to_session": after["session_id"],
                "label_a": before["component_id"],
                "label_b": after["component_id"],
                "volume_a_mm3": round(volume_a, 1),
                "volume_b_mm3": round(volume_b, 1),
                "dice": round(2 * intersection / (voxels_a + voxels_b), 3)
                        if (voxels_a + voxels_b) else 0.0,
                # 1.0 — меньший очаг целиком внутри большего: границу
                # перерисовали, очаг не сместился.
                "containment": round(intersection / min(voxels_a, voxels_b), 3)
                               if min(voxels_a, voxels_b) else 0.0,
                "relative_change": round((volume_b - volume_a) / volume_a, 3)
                                   if volume_a else 0.0,
                "absolute_change_mm3": round(abs(volume_b - volume_a), 1),
            })
    return rows


def summarise(rows) -> dict:
    """Сводка по парам: шум границы и что дали бы пороги."""
    if not rows:
        return {}
    dice = np.array([r["dice"] for r in rows])
    containment = np.array([r["containment"] for r in rows])
    relative = np.array([abs(r["relative_change"]) for r in rows])
    absolute = np.array([r["absolute_change_mm3"] for r in rows])
    return {
        "pairs": len(rows),
        "dice_median": round(float(np.median(dice)), 3),
        "dice_min": round(float(dice.min()), 3),
        "dice_max": round(float(dice.max()), 3),
        "containment_median": round(float(np.median(containment)), 3),
        "fully_nested": int((containment >= 0.999).sum()),
        "over_relative_25": int((relative > 0.25).sum()),
        "over_previous_floor": int((absolute >= PREVIOUS_ABSOLUTE_FLOOR_MM3).sum()),
        "over_both": int(((relative > 0.25)
                          & (absolute >= PREVIOUS_ABSOLUTE_FLOOR_MM3)).sum()),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--min-lesion-volume-mm3", type=float, default=5.0)
    parser.add_argument("--list", action="store_true",
                        help="печатать каждую пару, а не только сводку")
    args = parser.parse_args(argv)

    found = discover_ms_sessions(args.data_root)
    if not found:
        print(f"Сессий РС под {args.data_root} не найдено.")
        return 1

    all_rows = []
    for subject, sessions in found.items():
        if len(sessions) < 2:
            continue
        rows = matched_pairs(subject, sessions,
                             min_volume=args.min_lesion_volume_mm3)
        all_rows.extend(rows)
        summary = summarise(rows)
        if not summary:
            continue
        print(f"== {subject} ({len(sessions)} сессий) ==")
        print(f"  сопоставленных пар очагов: {summary['pairs']}")
        print(f"  Dice границы: медиана {summary['dice_median']}, "
              f"от {summary['dice_min']} до {summary['dice_max']}")
        print(f"  вложенность: медиана {summary['containment_median']}, "
              f"полностью вложенных {summary['fully_nested']}")
        print(f"  пересекают 25%: {summary['over_relative_25']} из {summary['pairs']}")
        print(f"  пересекли бы прежние 30 мм³: {summary['over_previous_floor']}")
        print(f"  пересекают ОБА порога: {summary['over_both']}")
        print()
        if args.list:
            print(f"  {'трек':<16}{'пара':<20}{'V1':>8}{'V2':>8}{'Dice':>7}"
                  f"{'вложен.':>9}{'изм.':>8}")
            for r in sorted(rows, key=lambda r: r["dice"]):
                print(f"  {r['track_id']:<16}"
                      f"{r['from_session'] + '→' + r['to_session']:<20}"
                      f"{r['volume_a_mm3']:>8.0f}{r['volume_b_mm3']:>8.0f}"
                      f"{r['dice']:>7.2f}{r['containment']:>9.2f}"
                      f"{100 * r['relative_change']:>+7.0f}%")
            print()

    if len(found) > 1 and all_rows:
        total = summarise(all_rows)
        print("== все пациенты ==")
        for key, value in total.items():
            print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
