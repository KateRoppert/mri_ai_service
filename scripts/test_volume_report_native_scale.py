"""Отчёт объёмов и лобарный отчёт обязаны показывать ОДИН объём.

Объёмный отчёт считается на этапе 06, прямо по атласной маске, когда
нативной ещё не существует — она появляется на этапе 07. Пока регистрация
жёсткая, это неважно: Rigid сохраняет объём. С Affine атласные кубические
сантиметры перестают быть объёмом опухоли пациента, и два раздела интерфейса
начинают показывать разные числа для одного и того же.

Поэтому этап 07, создав нативные маски, пересчитывает отчёт объёмов тем же
множителем, которым лобарный отчёт пересчитывает свои.
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compute_volumes import (compute_and_save_volume_report,
                             native_volume_scale, rescale_volume_report)


def _save(path: Path, data: np.ndarray, zooms=(1.0, 1.0, 1.0)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.int16), np.diag([*zooms, 1.0])), str(path))
    return path


def _mask(tmp_path: Path, core=200, edema=400) -> Path:
    """Атласная маска: `core` вокселей ядра (класс 4) и `edema` отёка (класс 2)."""
    data = np.zeros((20, 20, 20), dtype=np.int16)
    flat = data.reshape(-1)
    flat[:core] = 4
    flat[core:core + edema] = 2
    return _save(tmp_path / "sub-001_ses-001_t1c_segmask.nii.gz", data)


def _native(mask_path: Path, voxels: int, modality="t1c") -> Path:
    data = np.zeros((20, 20, 20), dtype=np.int16)
    data.reshape(-1)[:voxels] = 4
    return _save(mask_path.parent / mask_path.name.replace(
        "_segmask.nii.gz", f"_segmask_native_{modality}.nii.gz"), data)


# ------------------------------------------------------------ множитель

def test_the_scale_is_one_without_a_native_mask(tmp_path):
    assert native_volume_scale(_mask(tmp_path)) == (1.0, "atlas")


def test_the_scale_is_one_when_the_transform_preserved_volume(tmp_path):
    """Rigid: нативный и атласный объёмы совпадают — пересчитывать нечего."""
    mask = _mask(tmp_path, core=200, edema=400)
    _native(mask, 600)

    assert native_volume_scale(mask) == (1.0, "native")


def test_the_scale_uses_the_whole_mask_not_the_tumour_core(tmp_path):
    """Множитель — свойство преобразования, а не набора классов.

    Поделив ядро на полный нативный объём, получили бы отношение «всё к
    ядру»: на живом пациенте 3.06 вместо 0.97.
    """
    mask = _mask(tmp_path, core=200, edema=400)
    _native(mask, 300)      # пространство сжалось вдвое: 600 -> 300

    scale, space = native_volume_scale(mask)

    assert space == "native"
    assert scale == pytest.approx(0.5)


def test_an_empty_native_mask_is_treated_as_a_stage_07_failure(tmp_path):
    """Множитель 0 стёр бы объём из отчёта, и врач увидел бы «опухоли нет»."""
    mask = _mask(tmp_path)
    _native(mask, 0)

    assert native_volume_scale(mask) == (1.0, "atlas")


# --------------------------------------------------------- пересчёт отчёта

def test_the_report_is_rescaled_to_the_native_mask(tmp_path):
    mask = _mask(tmp_path, core=200, edema=400)
    compute_and_save_volume_report(mask)
    _native(mask, 300)

    rescale_volume_report(mask)

    report = json.loads((mask.parent / "sub-001_ses-001_t1c_volume_report.json")
                        .read_text(encoding="utf-8"))
    assert report["total_tumor"]["volume_mm3"] == pytest.approx(100.0)
    assert report["clinical"]["ce_positive"]["volume_mm3"] == pytest.approx(100.0)
    assert report["volume_space"] == "native"
    assert report["volume_scale_factor"] == pytest.approx(0.5)


def test_voxel_counts_stay_honest_after_rescaling(tmp_path):
    """Вокселей столько, сколько их есть в атласной маске: пересчитан объём,
    а не счётчик. Иначе число перестанет соответствовать самой маске."""
    mask = _mask(tmp_path, core=200, edema=400)
    compute_and_save_volume_report(mask)
    _native(mask, 300)

    rescale_volume_report(mask)

    report = json.loads((mask.parent / "sub-001_ses-001_t1c_volume_report.json")
                        .read_text(encoding="utf-8"))
    assert report["total_tumor"]["voxel_count"] == 200


def test_rescaling_without_a_native_mask_leaves_the_report_alone(tmp_path):
    mask = _mask(tmp_path, core=200, edema=400)
    compute_and_save_volume_report(mask)
    before = (mask.parent / "sub-001_ses-001_t1c_volume_report.json").read_text(
        encoding="utf-8")

    rescale_volume_report(mask)

    report = json.loads((mask.parent / "sub-001_ses-001_t1c_volume_report.json")
                        .read_text(encoding="utf-8"))
    assert report["total_tumor"]["volume_mm3"] == pytest.approx(200.0)
    assert report["volume_space"] == "atlas"


def test_the_text_report_is_rewritten_too(tmp_path):
    """Врач может открыть текстовую версию: расходиться им нельзя."""
    mask = _mask(tmp_path, core=200, edema=400)
    compute_and_save_volume_report(mask)
    _native(mask, 300)

    rescale_volume_report(mask)

    text = (mask.parent / "sub-001_ses-001_t1c_volume_report.txt").read_text(
        encoding="utf-8")
    assert "0.1000" in text or "0.1" in text


def test_the_two_reports_agree_after_rescaling(tmp_path):
    """Сквозная проверка ради которой всё и делается."""
    from lobar_analysis import LobarAnalyzer

    atlas = np.zeros((20, 20, 20), dtype=np.int16)
    atlas[:10] = 1
    atlas_path = _save(tmp_path / "atlas.nii.gz", atlas)
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({
        "atlas_name": "t",
        "lobes": {"frontal": {"name_en": "F", "name_ru": "Лобная", "color": "#000"}},
        "regions": {"1": {"lobe": "frontal", "name_en": "F1"}},
    }), encoding="utf-8")

    mask = _mask(tmp_path, core=200, edema=400)
    compute_and_save_volume_report(mask)
    _native(mask, 300)
    rescale_volume_report(mask)

    volumes = json.loads((mask.parent / "sub-001_ses-001_t1c_volume_report.json")
                         .read_text(encoding="utf-8"))
    lobar = LobarAnalyzer(atlas_path, mapping).analyze_mask(mask)

    assert (volumes["total_tumor"]["volume_mm3"]
            == pytest.approx(lobar["total_lesion_volume_mm3"]))
