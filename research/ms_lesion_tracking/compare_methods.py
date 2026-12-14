#!/usr/bin/env python3
"""Насколько расходятся два метода динамики РС — и что меняет связность.

Шаг A задачи `docs/superpowers/specs/2026-12-14-ms-lesion-tracking-design.md`:
измерить расхождение ДО того, как врач увидит новые числа.

Сравниваются на одних и тех же масках:

    backend/lesion_diff.py    — попарно, дилатация по Чебышёву, один-ко-многим,
                                порог роста «ИЛИ»
    backend/lesion_tracks.py  — сквозные треки, венгерское сопоставление по
                                расстояниям в миллиметрах, один-к-одному,
                                порог роста «И»

Плюс отдельный замер связности: `scripts/lesion_stats.py` размечает очаги
6-связностью (умолчание scipy у вызова без `structure`), а апстрим трекинга —
26-связностью. Это разное РАЗБИЕНИЕ на очаги, и вопрос «не перейти ли всему
сервису на 26» требует чисел. Маски здесь уже загружены, замер почти бесплатен.

Читает только готовые выходы пайплайна. Ни GPU, ни предобработки, ни
сегментации не нужно.

    source venv/bin/activate
    python research/ms_lesion_tracking/compare_methods.py
    python research/ms_lesion_tracking/compare_methods.py --data-root /mnt/datastorage/...

Ничего не пишет: таблицы печатаются в stdout, результат переносится в README.md
руками вместе с выводами.
"""
import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml
from scipy.ndimage import generate_binary_structure
from scipy.ndimage import label as ndimage_label

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "backend"))

from lesion_diff import compare_labeled_masks  # noqa: E402
from lesion_tracks import build_tracks, load_component_map  # noqa: E402
from track_divergence import compare_verdicts  # noqa: E402
from vendor.ms_lesion_tracking.lesion_tracking import MatchConfig  # noqa: E402

REPO = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA_ROOT = REPO / "demo_workspace" / "input"

#: Связности, как их задаёт scipy. 6 — то, чем размечает наш Этап 08
#: (умолчание `ndimage.label` без `structure`); 26 — умолчание апстрима.
CONNECTIVITY_STRUCTURES = {
    6: generate_binary_structure(3, 1),
    18: generate_binary_structure(3, 2),
    26: np.ones((3, 3, 3)),
}


def _session_sort_key(session_id: str):
    """ses-002 раньше ses-010: лексикографически было бы наоборот."""
    digits = "".join(c for c in session_id if c.isdigit())
    return (int(digits) if digits else 0, session_id)


def discover_ms_sessions(data_root: Path) -> dict:
    """Сессии РС в выходах пайплайна: {subject: [(session_id, путь), ...]}.

    Сессии отсортированы по номеру. Один пациент мог обрабатываться разными
    прогонами в разное время, поэтому сессии склеиваются по субъекту, а не по
    каталогу прогона.

    Глиобластома не берётся: у неё очаг один и динамика считается объёмами по
    клиническим классам, а не сопоставлением отдельных очагов.
    """
    found: dict = {}
    for path in sorted(Path(data_root).rglob("*_segmask_labels.nii.gz")):
        parts = path.parts
        if "multiple_sclerosis" not in parts:
            continue
        subject = next((p for p in parts if p.startswith("sub-")), None)
        session = next((p for p in parts if p.startswith("ses-")), None)
        if not subject or not session:
            continue
        found.setdefault(subject, []).append((session, path))

    for subject, sessions in found.items():
        unique = {session_id: p for session_id, p in sessions}
        found[subject] = sorted(unique.items(), key=lambda s: _session_sort_key(s[0]))
    return found


def _diff_config() -> dict:
    config = yaml.safe_load(
        (REPO / "configs" / "ms_longitudinal_config.yaml").read_text(encoding="utf-8"))
    return {
        "growth_threshold_relative": config["growth_threshold_relative"],
        "growth_threshold_absolute_cm3": config["growth_threshold_absolute_cm3"],
        "dilation_voxels": config["dilation_voxels"],
    }


def compare_patient(subject: str, sessions: list) -> dict:
    """Оба метода по каждой паре соседних сессий одного пациента."""
    if len(sessions) < 2:
        return {"subject": subject, "pairs": []}

    tracks = build_tracks(subject, sessions, config=MatchConfig())
    diff_params = _diff_config()

    pairs = []
    for (prev_id, prev_path), (curr_id, curr_path) in zip(sessions[:-1], sessions[1:]):
        diff = compare_labeled_masks(prev_path, curr_path, **diff_params)
        divergence = compare_verdicts(diff, tracks, prev_id, curr_id)

        events = [p["event"] for track in tracks["tracks"]
                  for p in track["points"] if p["session_id"] == curr_id]
        pairs.append({
            "from_session": prev_id,
            "to_session": curr_id,
            "old": {
                "new": diff["new_count"], "growing": diff["growing_count"],
                "stable": diff["stable_count"], "resolved": diff["resolved_count"],
            },
            "new": {
                event: events.count(event)
                for event in ("new", "growing", "shrinking", "stable", "disappeared")
            },
            "conflict_count": divergence["conflict_count"],
            "new_category_count": divergence["new_category_count"],
            "conflicts": divergence["conflicts"],
            "new_categories": divergence["new_categories"],
        })

    return {"subject": subject, "pairs": pairs, "track_count": len(tracks["tracks"])}


def connectivity_report(path: Path, min_lesion_volume_mm3: float = 5.0) -> dict:
    """Что меняет связность на одной сессии: {связность: {счёт, объём, ...}}.

    Считается по БИНАРНОЙ маске, размеченной заново каждой из трёх связностей —
    именно так и выглядел бы переход сервиса на другое значение.

    Суммарный объём поражения от связности не зависит по построению: бинарная
    маска одна и та же, меняется только её разбиение на пронумерованные куски.
    Расхождение в строке `total_volume_mm3` возникает лишь из-за фильтра —
    слияние может поднять крошку выше порога.
    """
    img = nib.load(str(path))
    data = np.asarray(img.dataobj)
    binary = data > 0
    voxel_mm3 = float(np.prod(np.abs(np.diag(img.affine[:3, :3]))))

    report = {}
    for connectivity, structure in CONNECTIVITY_STRUCTURES.items():
        labeled, count = ndimage_label(binary, structure=structure)
        volumes = np.bincount(labeled.ravel())[1:] * voxel_mm3
        kept = volumes[volumes >= min_lesion_volume_mm3]
        report[connectivity] = {
            "components": int(count),
            "lesion_count": int(len(kept)),
            "total_volume_mm3": round(float(kept.sum()), 1),
            "largest_mm3": round(float(kept.max()), 1) if len(kept) else 0.0,
        }
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                        help="корень с выходами пайплайна")
    parser.add_argument("--min-lesion-volume-mm3", type=float, default=5.0)
    args = parser.parse_args(argv)

    sessions_by_subject = discover_ms_sessions(args.data_root)
    if not sessions_by_subject:
        print(f"Сессий РС под {args.data_root} не найдено — замерять нечего.")
        print("Укажите каталог с выходами пайплайна через --data-root.")
        return 1

    print(f"Пациентов РС: {len(sessions_by_subject)}\n")

    print("== Расхождение методов ==\n")
    header = (f"{'пациент':<12} {'пара':<22} {'старый (н/р/с/и)':<18} "
              f"{'новый (н/р/у/с/и)':<20} {'конфл.':>7} {'нов.кат.':>9}")
    print(header)
    print("-" * len(header))

    totals = {"pairs": 0, "conflicts": 0, "new_categories": 0}
    for subject, sessions in sessions_by_subject.items():
        result = compare_patient(subject, sessions)
        for pair in result["pairs"]:
            old = pair["old"]
            new = pair["new"]
            old_cell = "/".join(str(old[k]) for k in
                                ("new", "growing", "stable", "resolved"))
            new_cell = "/".join(str(new[k]) for k in
                                ("new", "growing", "shrinking", "stable",
                                 "disappeared"))
            pair_cell = f"{pair['from_session']}→{pair['to_session']}"
            print(f"{subject:<12} {pair_cell:<22} {old_cell:<18} "
                  f"{new_cell:<20} "
                  f"{pair['conflict_count']:>7} {pair['new_category_count']:>9}")
            totals["pairs"] += 1
            totals["conflicts"] += pair["conflict_count"]
            totals["new_categories"] += pair["new_category_count"]

    print(f"\nПар: {totals['pairs']}, противоречий: {totals['conflicts']}, "
          f"новых категорий: {totals['new_categories']}")

    print("\n== Связность ==\n")
    header = (f"{'сессия':<30} {'связн.':>7} {'компонент':>10} {'очагов':>8} "
              f"{'объём мм³':>11} {'крупнейший':>11}")
    print(header)
    print("-" * len(header))
    for subject, sessions in sessions_by_subject.items():
        for session_id, path in sessions:
            report = connectivity_report(path, args.min_lesion_volume_mm3)
            for connectivity, row in report.items():
                print(f"{subject + ' ' + session_id:<30} {connectivity:>7} "
                      f"{row['components']:>10} {row['lesion_count']:>8} "
                      f"{row['total_volume_mm3']:>11} {row['largest_mm3']:>11}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
