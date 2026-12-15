"""Перевод объёмов из пространства атласа в настоящий объём пациента.

Маски очагов живут на атласной сетке: там считается и сопоставление, и зоны
McDonald. Но объём, измеренный в этом пространстве, равен объёму очага
пациента только пока регистрация сохраняет объём. `Rigid` сохраняет,
`Affine` нет: на ГБМ-пациенте он растянул мозг до 103% объёма шаблона, и
опухоль «выросла» с 32.9 до 47.1 см³ при неизменных 95-98 см³ в нативном
пространстве.

Для РС это задевает больше, чем отчёт: пороги очага и роста заданы в мм³ и
обязаны применяться к настоящему объёму, иначе на одном пациенте
отфильтруется не то, что на другом.
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from native_volume import native_volume_scale


def _save(path: Path, data: np.ndarray, zooms=(1.0, 1.0, 1.0)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.int16), np.diag([*zooms, 1.0])), str(path))
    return path


def _atlas_mask(tmp_path: Path, voxels: int, suffix="_segmask.nii.gz") -> Path:
    data = np.zeros((20, 20, 20), dtype=np.int16)
    data.reshape(-1)[:voxels] = 1
    return _save(tmp_path / f"sub-001_ses-001_t1{suffix}", data)


def _native(tmp_path: Path, voxels: int, modality="t1") -> Path:
    data = np.zeros((20, 20, 20), dtype=np.int16)
    data.reshape(-1)[:voxels] = 1
    return _save(tmp_path / f"sub-001_ses-001_t1_segmask_native_{modality}.nii.gz", data)


def test_no_native_mask_means_no_rescaling(tmp_path):
    assert native_volume_scale(_atlas_mask(tmp_path, 400)) == (1.0, "atlas")


def test_a_volume_preserving_transform_gives_one(tmp_path):
    """Rigid: ничего не меняется, и это проверяемо, а не на веру."""
    mask = _atlas_mask(tmp_path, 400)
    _native(tmp_path, 400)

    assert native_volume_scale(mask) == (1.0, "native")


def test_a_scaling_transform_is_undone(tmp_path):
    mask = _atlas_mask(tmp_path, 400)
    _native(tmp_path, 300)

    scale, space = native_volume_scale(mask)

    assert space == "native" and scale == pytest.approx(0.75)


def test_a_labels_mask_resolves_to_the_same_native_file(tmp_path):
    """Лонгитюд РС читает `_segmask_labels.nii.gz`, а не `_segmask.nii.gz`.

    Нативная маска у них общая: обе происходят из одной сегментации.
    """
    labels = _atlas_mask(tmp_path, 400, suffix="_segmask_labels.nii.gz")
    _native(tmp_path, 300)

    assert native_volume_scale(labels) == (pytest.approx(0.75), "native")


def test_the_modality_comes_from_the_mask_name(tmp_path):
    """У РС опорная модальность t1, у ГБМ t1c — берём из имени, не угадываем."""
    labels = _atlas_mask(tmp_path, 400, suffix="_segmask_labels.nii.gz")
    _native(tmp_path, 300, "t1")
    _native(tmp_path, 999, "t2fl")      # чужая сетка, чужой объём

    assert native_volume_scale(labels)[0] == pytest.approx(0.75)


def test_an_empty_native_mask_is_a_stage_07_failure_not_a_zero_lesion(tmp_path):
    """Множитель 0 обнулил бы все очаги разом."""
    mask = _atlas_mask(tmp_path, 400)
    _native(tmp_path, 0)

    assert native_volume_scale(mask) == (1.0, "atlas")


def test_an_unreadable_native_mask_does_not_raise(tmp_path):
    mask = _atlas_mask(tmp_path, 400)
    (tmp_path / "sub-001_ses-001_t1_segmask_native_t1.nii.gz").write_text("мусор")

    assert native_volume_scale(mask) == (1.0, "atlas")


def test_an_unexpected_file_name_is_left_alone(tmp_path):
    other = _save(tmp_path / "что-то.nii.gz", np.ones((4, 4, 4), dtype=np.int16))

    assert native_volume_scale(other) == (1.0, "atlas")


def test_anisotropic_native_voxels_are_measured_in_millimetres(tmp_path):
    """Нативная сетка часто анизотропна: 400 вокселей по 0.5 мм³ — это 200 мм³."""
    mask = _atlas_mask(tmp_path, 400)
    data = np.zeros((20, 20, 20), dtype=np.int16)
    data.reshape(-1)[:400] = 1
    _save(tmp_path / "sub-001_ses-001_t1_segmask_native_t1.nii.gz", data,
          zooms=(0.5, 1.0, 1.0))

    assert native_volume_scale(mask)[0] == pytest.approx(0.5)


def test_the_two_copies_agree(tmp_path):
    """backend/native_volume и scripts/compute_volumes — намеренные копии.

    Слои разворачиваются независимо и не импортируют друг друга (та же
    причина, по которой продублирован MIN_LESION_VOLUME_MM3). Копии обязаны
    давать одно число: разойдясь, они дадут разный объём одного очага во
    вкладке траекторий и в отчёте этапа 08.

    Так уже случилось при первой реализации: scripts не знал про файлы
    `_segmask_labels` и возвращал 1.0 там, где backend возвращал 1.0043.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from compute_volumes import native_volume_scale as scripts_scale

    for suffix in ("_segmask.nii.gz", "_segmask_labels.nii.gz"):
        case = tmp_path / suffix.strip(".nig_z")
        mask = _atlas_mask(case, 400, suffix=suffix)
        _native(case, 300)

        assert native_volume_scale(mask) == scripts_scale(mask), suffix


# ---------------------------------------- множитель из самой трансформации

def _run_tree(tmp_path: Path, det_scale: float = 1.0):
    """Дерево прогона: маска в segmentation/, трансформация в transformations/."""
    from scipy.io import savemat

    seg = tmp_path / "segmentation" / "sub-001" / "ses-001" / "anat" / "multiple_sclerosis"
    data = np.zeros((20, 20, 20), dtype=np.int16)
    data.reshape(-1)[:400] = 1
    mask = _save(seg / "sub-001_ses-001_t1_segmask_labels.nii.gz", data)

    tr = tmp_path / "transformations" / "sub-001" / "ses-001" / "anat"
    tr.mkdir(parents=True, exist_ok=True)
    matrix = np.eye(3) * (det_scale ** (1 / 3))
    savemat(str(tr / "sub-001_ses-001_t1_to_atlas.mat"),
            {"AffineTransform_float_3_3": np.concatenate(
                [matrix.ravel(), np.zeros(3)]).reshape(12, 1).astype(np.float32),
             "fixed": np.zeros((3, 1), dtype=np.float32)})
    return mask


def test_the_transform_determinant_is_preferred_over_the_mask_ratio(tmp_path):
    """Определитель точен, отношение масок несёт шум интерполяции.

    На жёсткой регистрации det равен ровно 1.0, а отношение масок у мелких
    очагов РС гуляло до ±3% — то есть вносило бы поправку там, где править
    нечего, и сдвинуло бы все уже измеренные объёмы.
    """
    mask = _run_tree(tmp_path, det_scale=0.5)
    # Нативная маска нарочно противоречит трансформации: верить надо ей.
    _save(mask.parent / "sub-001_ses-001_t1_segmask_native_t1.nii.gz",
          np.zeros((20, 20, 20), dtype=np.int16))

    scale, space = native_volume_scale(mask)

    assert space == "transform"
    assert scale == pytest.approx(0.5, abs=1e-4)


def test_a_rigid_transform_changes_nothing(tmp_path):
    """Главное свойство: существующие прогоны не должны сдвинуться."""
    mask = _run_tree(tmp_path, det_scale=1.0)

    assert native_volume_scale(mask) == (pytest.approx(1.0, abs=1e-6), "transform")


def test_the_mask_ratio_is_the_fallback_when_no_transform_is_found(tmp_path):
    """Данные, пришедшие из Kappa, каталога трансформаций не имеют."""
    mask = _atlas_mask(tmp_path, 400)
    _native(tmp_path, 300)

    assert native_volume_scale(mask) == (pytest.approx(0.75), "native")
