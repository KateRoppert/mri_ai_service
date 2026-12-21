"""Тесты замера расхождения двух методов динамики РС.

Данные строятся numpy'ем во временном каталоге: сам замер требует настоящих
сессий РС, а тесты проверяют сборку входа и форму отчёта.
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "backend"))

from compare_methods import (connectivity_report, discover_ms_sessions,
                            compare_patient)


def _session(root: Path, run: str, subject: str, session: str,
             grid: np.ndarray) -> Path:
    """Разложить карту меток по дереву выходов пайплайна."""
    directory = (root / run / "segmentation" / subject / session / "anat"
                 / "multiple_sclerosis")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{subject}_{session}_t1_segmask_labels.nii.gz"
    nib.save(nib.Nifti1Image(grid.astype(np.int32), np.eye(4)), str(path))
    return path


def _cube(grid, label, corner, size):
    z, y, x = corner
    dz, dy, dx = size
    grid[z:z + dz, y:y + dy, x:x + dx] = label
    return grid


def _empty(shape=(24, 24, 24)):
    return np.zeros(shape, dtype=np.int32)


def test_sessions_are_discovered_in_time_order(tmp_path):
    """Порядок сессий решает, что считается «предыдущей».

    Лексикографически ses-010 идёт перед ses-002, и тогда «предыдущей» станет
    более поздняя сессия: все вердикты перевернутся, а отчёт будет выглядеть
    правдоподобно.
    """
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    for session in ("ses-002", "ses-010", "ses-001"):
        _session(tmp_path, "run", "sub-001", session, grid)

    found = discover_ms_sessions(tmp_path)

    assert [s for s, _ in found["sub-001"]] == ["ses-001", "ses-002", "ses-010"]


def test_patients_are_kept_apart(tmp_path):
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    _session(tmp_path, "run", "sub-001", "ses-001", grid)
    _session(tmp_path, "run", "sub-002", "ses-001", grid)

    assert set(discover_ms_sessions(tmp_path)) == {"sub-001", "sub-002"}


def test_sessions_of_one_patient_across_runs_are_joined(tmp_path):
    """Один пациент мог обрабатываться разными прогонами в разное время."""
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    _session(tmp_path, "run-a", "sub-001", "ses-001", grid)
    _session(tmp_path, "run-b", "sub-001", "ses-002", grid)

    assert len(discover_ms_sessions(tmp_path)["sub-001"]) == 2


def test_glioblastoma_sessions_are_not_picked_up(tmp_path):
    """У глио динамика считается объёмами, а не сопоставлением очагов."""
    directory = (tmp_path / "run" / "segmentation" / "sub-001" / "ses-001"
                 / "anat" / "glioblastoma")
    directory.mkdir(parents=True)
    nib.save(nib.Nifti1Image(_empty(), np.eye(4)),
             str(directory / "sub-001_ses-001_t1c_segmask_labels.nii.gz"))

    assert discover_ms_sessions(tmp_path) == {}


def test_a_patient_with_one_session_is_reported_as_having_no_pairs(tmp_path):
    """Сравнивать не с чем — такой пациент в таблицу не идёт, но и не падает."""
    grid = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))
    _session(tmp_path, "run", "sub-001", "ses-001", grid)

    result = compare_patient("sub-001", discover_ms_sessions(tmp_path)["sub-001"])

    assert result["pairs"] == []


def test_a_pair_is_reported_with_both_methods_and_their_divergence(tmp_path):
    """Форма строки отчёта: счёта обоих методов рядом и расхождение между ними."""
    before = _cube(_empty(), 1, (4, 4, 4), (6, 6, 6))   # 216 мм³
    after = _cube(_empty(), 1, (4, 4, 4), (4, 4, 4))    # 64 мм³ — регресс
    _session(tmp_path, "run", "sub-001", "ses-001", before)
    _session(tmp_path, "run", "sub-001", "ses-002", after)

    result = compare_patient("sub-001", discover_ms_sessions(tmp_path)["sub-001"])

    assert len(result["pairs"]) == 1
    pair = result["pairs"][0]
    assert (pair["from_session"], pair["to_session"]) == ("ses-001", "ses-002")
    # Старый метод регресс не различает, новый называет его shrinking:
    # это новая категория, а не противоречие.
    assert pair["new_category_count"] == 1
    assert pair["conflict_count"] == 0
    assert "old" in pair and "new" in pair


def test_connectivity_report_counts_lesions_for_all_three_structures(tmp_path):
    """6 / 18 / 26 дают разное РАЗБИЕНИЕ, а не разную нумерацию.

    Два кубика, соприкасающиеся только углом: 6-связность видит два очага,
    26-связность — один.
    """
    grid = _empty()
    _cube(grid, 1, (4, 4, 4), (3, 3, 3))      # занимает 4..6
    _cube(grid, 2, (7, 7, 7), (3, 3, 3))      # начинается с 7 — касание углом
    path = _session(tmp_path, "run", "sub-001", "ses-001", grid)

    report = connectivity_report(path, min_lesion_volume_mm3=5.0)

    assert report[6]["lesion_count"] == 2
    assert report[26]["lesion_count"] == 1
    # Объём поражения от связности не зависит: маска одна, меняется разбиение.
    assert report[6]["total_volume_mm3"] == report[26]["total_volume_mm3"]


# ================================================== устойчивость границы

def test_a_nested_lesion_is_reported_as_boundary_redraw(tmp_path):
    """Вложенность 1.0 означает «границу перерисовали», а не «очаг сместился».

    Это главный диагностический признак: при сдвиге пересечение меньше
    обоих объёмов, при перерисовке — равно меньшему.
    """
    from boundary_stability import matched_pairs

    small = _cube(_empty(), 1, (6, 6, 6), (3, 3, 3))    # 27 мм³
    big = _cube(_empty(), 1, (5, 5, 5), (5, 5, 5))      # 125 мм³, содержит малый
    sessions = [("ses-001", _session(tmp_path, "r", "sub-001", "ses-001", small)),
                ("ses-002", _session(tmp_path, "r", "sub-001", "ses-002", big))]

    rows = matched_pairs("sub-001", sessions)

    assert len(rows) == 1
    assert rows[0]["containment"] == 1.0
    assert rows[0]["dice"] < 0.5


def test_a_displaced_lesion_is_not_reported_as_nested(tmp_path):
    """Контроль: при сдвиге вложенность строго меньше единицы."""
    from boundary_stability import matched_pairs

    first = _cube(_empty(), 1, (6, 6, 6), (4, 4, 4))
    second = _cube(_empty(), 1, (8, 6, 6), (4, 4, 4))   # сдвиг на 2 вокселя
    sessions = [("ses-001", _session(tmp_path, "r", "sub-001", "ses-001", first)),
                ("ses-002", _session(tmp_path, "r", "sub-001", "ses-002", second))]

    rows = matched_pairs("sub-001", sessions)

    assert rows and rows[0]["containment"] < 1.0


def test_the_summary_separates_the_two_thresholds():
    """Главный вопрос замера: что ограничивает — проценты или миллиметры."""
    from boundary_stability import summarise

    rows = [
        # +350% но всего +28 мм³: проходит относительный, не проходит прежний
        {"dice": 0.2, "containment": 1.0, "relative_change": 3.5,
         "absolute_change_mm3": 28.0},
        # +10% но +100 мм³: наоборот
        {"dice": 0.9, "containment": 0.9, "relative_change": 0.1,
         "absolute_change_mm3": 100.0},
    ]

    s = summarise(rows)

    assert s["over_relative_25"] == 1
    assert s["over_previous_floor"] == 1
    assert s["over_both"] == 0
