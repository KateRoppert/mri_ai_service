"""Объёмы очагов РС меряются в пространстве пациента, а не атласа.

Та же причина, что у ГБМ: аффинная регистрация масштабирует, и атласные
миллиметры перестают быть объёмом очага. У РС это задевает больше, чем
отображение — порог очага 5 мм³ клинический и применяется к этому же числу.
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lesion_stats import compute_lesion_stats


def _save(path: Path, data: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.int16), np.eye(4)), str(path))
    return path


def _scene(tmp_path: Path, atlas_voxels: int, native_voxels=None):
    data = np.zeros((20, 20, 20), dtype=np.int16)
    data.reshape(-1)[:atlas_voxels] = 1
    mask = _save(tmp_path / "sub-001_ses-001_t1_segmask.nii.gz", data)
    if native_voxels is not None:
        nat = np.zeros((20, 20, 20), dtype=np.int16)
        nat.reshape(-1)[:native_voxels] = 1
        _save(tmp_path / "sub-001_ses-001_t1_segmask_native_t1.nii.gz", nat)
    return mask


def test_lesion_volumes_follow_the_native_mask(tmp_path):
    mask = _scene(tmp_path, atlas_voxels=100, native_voxels=50)

    stats, _labeled, _affine, _kept = compute_lesion_stats(mask)

    assert stats["total_volume_cm3"] == pytest.approx(0.05)


def test_without_a_native_mask_nothing_changes(tmp_path):
    mask = _scene(tmp_path, atlas_voxels=100)

    stats, _labeled, _affine, _kept = compute_lesion_stats(mask)

    assert stats["total_volume_cm3"] == pytest.approx(0.1)


def test_the_noise_floor_is_applied_to_the_real_volume(tmp_path):
    """Очаг в 8 атласных вокселей при сжатии вдвое — это 4 мм³, ниже порога 5."""
    data = np.zeros((20, 20, 20), dtype=np.int16)
    data[2:4, 2:4, 2:4] = 1          # 8 вокселей, один связный очаг
    mask = _save(tmp_path / "sub-001_ses-001_t1_segmask.nii.gz", data)
    nat = np.zeros((20, 20, 20), dtype=np.int16)
    nat.reshape(-1)[:4] = 1
    _save(tmp_path / "sub-001_ses-001_t1_segmask_native_t1.nii.gz", nat)

    stats, _labeled, _affine, kept = compute_lesion_stats(mask)

    assert stats["lesion_count"] == 0 and kept == set()
