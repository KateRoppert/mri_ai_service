"""Объём в лобарном отчёте берётся из НАТИВНОЙ маски, а не из атласной.

Анализ локализации обязан идти в пространстве атласа — атлас живёт там.
Но ОБЪЁМ, который видит врач, измеряется в этом же пространстве, и это
верно только пока преобразование сохраняет объём.

Жёсткая регистрация его сохраняет (поворот и сдвиг), аффинная — нет. На
нашем пациенте переход Rigid → Affine растянул мозг с 71% до 103% объёма
шаблона, и опухоль в отчёте выросла со 100.5 до 142.3 см³, тогда как в
нативном пространстве она осталась прежней: 97.6 против 95.3 см³.

Проценты по долям при этом верны всегда: это отношение счётчиков вокселей
внутри одного пространства, масштаб сокращается. Поэтому починка такая —
доли берём из атласного пространства, абсолютные объёмы пересчитываем от
нативной маски.
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compute_volumes import native_volume_scale
from lobar_analysis import LobarAnalyzer


def _save(path: Path, data: np.ndarray, zooms=(1.0, 1.0, 1.0)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.int16), np.diag([*zooms, 1.0])),
             str(path))
    return path


def _mapping(path: Path) -> Path:
    path.write_text(json.dumps({
        "atlas_name": "test atlas",
        "lobes": {
            "frontal": {"name_en": "Frontal Lobe", "name_ru": "Лобная доля",
                        "color": "#e74c3c"},
            "parietal": {"name_en": "Parietal Lobe", "name_ru": "Теменная доля",
                         "color": "#3498db"},
        },
        "regions": {
            "1": {"lobe": "frontal", "name_en": "F1"},
            "2": {"lobe": "parietal", "name_en": "P1"},
        },
    }), encoding="utf-8")
    return path


@pytest.fixture
def scene(tmp_path):
    """Атлас 2 долей, атласная маска 400 вокселей, нативная вдвое меньше."""
    atlas = np.zeros((10, 10, 10), dtype=np.int16)
    atlas[:5] = 1           # лобная
    atlas[5:] = 2           # теменная
    atlas_path = _save(tmp_path / "atlas.nii.gz", atlas)

    mask = np.zeros((10, 10, 10), dtype=np.int16)
    mask[2:6, :, :5] = 4    # 4x10x5 = 200 вокселей: 150 лобных, 50 теменных
    mask_path = _save(tmp_path / "seg" / "sub-001_ses-001_t1c_segmask.nii.gz", mask)

    analyzer = LobarAnalyzer(atlas_path, _mapping(tmp_path / "map.json"))
    return analyzer, mask_path, tmp_path


def _native(mask_path: Path, voxels: int, modality="t1c") -> Path:
    """Нативная маска с заданным числом вокселей, воксель 1 мм³."""
    data = np.zeros((20, 20, 20), dtype=np.int16)
    data.reshape(-1)[:voxels] = 4
    return _save(mask_path.parent / mask_path.name.replace(
        "_segmask.nii.gz", f"_segmask_native_{modality}.nii.gz"), data)


# ------------------------------------------------- поиск нативной маски

def test_the_native_mask_is_found_by_the_masks_own_modality(scene):
    """Опорная модальность зашита в имя маски: ..._t1c_segmask.nii.gz.

    Атласная маска здесь 200 вокселей, нативная t1c — 100, а подложенная
    t2 — 999. Множитель 0.5 доказывает, что взята именно t1c.
    """
    _, mask_path, _ = scene
    _native(mask_path, 100, "t1c")
    _native(mask_path, 999, "t2")        # чужая модальность — не она

    assert native_volume_scale(mask_path) == (pytest.approx(0.5), "native")


def test_a_missing_native_mask_leaves_the_scale_at_one(scene):
    _, mask_path, _ = scene

    assert native_volume_scale(mask_path) == (1.0, "atlas")


# --------------------------------------------------------- пересчёт

def test_absolute_volumes_are_rescaled_to_the_native_mask(scene):
    """Атласная маска 200 вокселей, нативная 100 → объёмы вдвое меньше."""
    analyzer, mask_path, _ = scene
    _native(mask_path, 100)

    report = analyzer.analyze_mask(mask_path)

    assert report["total_lesion_volume_mm3"] == pytest.approx(100.0)
    assert report["lobes"]["frontal"]["total_volume_mm3"] == pytest.approx(75.0)
    assert report["lobes"]["parietal"]["total_volume_mm3"] == pytest.approx(25.0)


def test_percentages_do_not_change_with_rescaling(scene):
    """Доли — отношение счётчиков в одном пространстве, масштаб сокращается."""
    analyzer, mask_path, _ = scene
    _native(mask_path, 100)
    rescaled = analyzer.analyze_mask(mask_path)

    for path in mask_path.parent.glob("*_native_*"):
        path.unlink()
    plain = analyzer.analyze_mask(mask_path)

    assert (rescaled["lobes"]["frontal"]["percent_of_lesion"]
            == plain["lobes"]["frontal"]["percent_of_lesion"] == pytest.approx(75.0))


def test_equal_dimensions_with_shifted_affine_still_use_world_coordinates(scene):
    analyzer, mask_path, _ = scene
    data = np.zeros((10, 10, 10), dtype=np.int16)
    data[4, 4, 4] = 4
    data[6, 4, 4] = 2
    affine = np.eye(4)
    affine[0, 3] = 1  # mask voxel x=4 is atlas voxel x=5, in the parietal lobe
    nib.save(nib.Nifti1Image(data, affine), mask_path)

    report = analyzer.analyze_mask(mask_path)

    assert set(report["lobes"]) == {"parietal"}
    assert report["lobes"]["parietal"]["percent_of_lesion"] == 100
    assert report["atlas_grid_checked"] is True
    assert report["lesion_basis"] == "tumor_core"


def test_the_report_says_which_space_the_volumes_are_in(scene):
    """Молча подменять единицу измерения нельзя: отчёт читает врач."""
    analyzer, mask_path, _ = scene
    _native(mask_path, 100)

    report = analyzer.analyze_mask(mask_path)

    assert report["volume_space"] == "native"
    assert report["volume_scale_factor"] == pytest.approx(0.5)
    assert report["atlas_space_volume_mm3"] == pytest.approx(200.0)


def test_without_a_native_mask_volumes_stay_in_atlas_space_and_say_so(scene):
    """Отсутствие нативной маски — повод честно пометить отчёт, а не угадывать."""
    analyzer, mask_path, _ = scene

    report = analyzer.analyze_mask(mask_path)

    assert report["volume_space"] == "atlas"
    assert report["volume_scale_factor"] == pytest.approx(1.0)
    assert report["total_lesion_volume_mm3"] == pytest.approx(200.0)


def test_an_empty_native_mask_does_not_zero_the_report(scene):
    """Пустая нативная маска — признак сбоя этапа 07, а не нулевой опухоли.

    Масштаб 0 стёр бы объём в отчёте, и врач увидел бы «опухоли нет» там,
    где она есть.
    """
    analyzer, mask_path, _ = scene
    _native(mask_path, 0)

    report = analyzer.analyze_mask(mask_path)

    assert report["volume_space"] == "atlas"
    assert report["total_lesion_volume_mm3"] == pytest.approx(200.0)


def test_class_volumes_are_rescaled_too(scene):
    """Классы BraTS внутри доли считаются тем же объёмом, что и доля."""
    analyzer, mask_path, _ = scene
    _native(mask_path, 100)

    report = analyzer.analyze_mask(mask_path)
    classes = report["lobes"]["frontal"]["classes"]

    assert sum(c["volume_mm3"] for c in classes.values()) == pytest.approx(75.0)


def test_the_scale_factor_ignores_which_classes_count_as_the_lesion(tmp_path):
    """Множитель — свойство ПРЕОБРАЗОВАНИЯ, а не набора классов.

    Отчёт считает «поражением» ядро опухоли, без отёка, а нативная маска
    содержит все классы. Поделив ядро на полный нативный объём, мы получили
    бы не геометрический масштаб, а отношение «всё к ядру» — на реальном
    пациенте это дало множитель 3.06 вместо 0.97, то есть завысило объём
    втрое вместо того, чтобы его исправить.

    Поэтому и числитель, и знаменатель берутся по ПОЛНОЙ маске.
    """
    atlas = np.zeros((10, 10, 10), dtype=np.int16)
    atlas[:5] = 1
    atlas[5:] = 2
    atlas_path = _save(tmp_path / "atlas.nii.gz", atlas)

    mask = np.zeros((10, 10, 10), dtype=np.int16)
    mask[0:2] = 4     # 200 вокселей ядра
    mask[2:6] = 2     # 400 вокселей отёка — в «поражение» не входят
    mask_path = _save(tmp_path / "seg" / "sub-001_ses-001_t1c_segmask.nii.gz", mask)

    # Нативная маска: те же 600 вокселей, пространство не сжималось.
    _native(mask_path, 600)

    analyzer = LobarAnalyzer(atlas_path, _mapping(tmp_path / "map.json"))
    report = analyzer.analyze_mask(mask_path)

    assert report["volume_scale_factor"] == pytest.approx(1.0)
    # Поражение = ядро, 200 вокселей, и множитель его не раздувает.
    assert report["total_lesion_volume_mm3"] == pytest.approx(200.0)
