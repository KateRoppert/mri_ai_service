"""Контракт вендоренного препроцессинга и модели MGMT.

Эти тесты сторожат ЧУЖОЙ код, а не наш. Их работа — упасть в день, когда
вендоренные файлы обновят из нового пакета автора с другими умолчаниями,
а обёртка сервиса останется прежней.

Почему именно эти величины. Ошибка препроцессинга здесь НЕ ПАДАЕТ: сеть
честно посчитает свёртки по перепутанным каналам или иначе нормированным
данным и выдаст правдоподобное число. А при AUC около 0.6 «плохо
предсказывает» — нормальное поведение модели, то есть отличить испорченную
сборку от исправной по выходу нельзя. Сторожить приходится заранее.

Происхождение и правила обращения — `vendor/PROVENANCE.md`.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

SERVICE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVICE_ROOT))

# Торч и MONAI живут в контейнере сервиса, а не в общем venv проекта. Эти
# тесты принадлежат сервису и прогоняются в его окружении; в общем прогоне
# они пропускаются, а не валят сборку чужим отсутствующим пакетом.
pytest.importorskip("torch", reason="torch живёт в контейнере mgmt-clf")

from vendor.preprocessing import (MNI_AFFINE, MNI_SHAPE, MODALITIES, TARGET,
                                  check_mni_grid, roi_bbox, wi_percentile)

#: Хэш чекпойнта из README автора. Он же проверяется в рантайме.
CHECKPOINT_SHA256 = "1e282a23bcc3575120a00974ac23fa0b1daef1b459e14e34ae0ba613bbe3ff71"


def test_channel_order_is_t1_t1ce_t2_flair():
    """Порядок каналов из весов не восстановить, а ошибка не падает.

    Четыре модальности дают 24 перестановки, и неверная даст уверенное
    правдоподобное число. Это единственное место, где порядок записан.
    """
    assert MODALITIES == ("T1", "T1CE", "T2", "FLAIR")


def test_the_input_tensor_is_ninety_six_cubed():
    assert TARGET == (96, 96, 96)


def test_the_frozen_grid_is_fsl_mni152_one_millimetre():
    """Авторский код сверяет affine с точностью 1e-4 и иначе отказывается."""
    assert MNI_SHAPE == (182, 218, 182)
    assert MNI_AFFINE.tolist() == [
        [-1.0, 0.0, 0.0, 90.0],
        [0.0, 1.0, 0.0, -126.0],
        [0.0, 0.0, 1.0, -72.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def test_a_volume_off_the_frozen_grid_is_refused():
    """Прогон на другом шаблоне (SRI24) не должен пройти молча."""
    with pytest.raises(ValueError):
        check_mni_grid((182, 218, 182), np.eye(4), (1.0, 1.0, 1.0))

    with pytest.raises(ValueError):
        check_mni_grid((240, 240, 155), MNI_AFFINE, (1.0, 1.0, 1.0))


def test_the_roi_dilation_is_ten_millimetres():
    """Правило ROI: вся опухоль, расширенная на 10 мм, затем бокс.

    На сетке 1 мм это десять вокселей в каждую сторону.
    """
    seg = np.zeros((60, 60, 60), dtype=np.float32)
    seg[30, 30, 30] = 1.0

    box = roi_bbox(seg, (1.0, 1.0, 1.0))

    assert [(s.start, s.stop) for s in box] == [(20, 41)] * 3


def test_the_roi_takes_every_label_not_just_the_core():
    """`seg > 0` — значит отёк тоже входит в область интереса."""
    seg = np.zeros((40, 40, 40), dtype=np.float32)
    seg[10, 10, 10] = 4.0   # усиливающаяся опухоль
    seg[30, 30, 30] = 2.0   # отёк

    box = roi_bbox(seg, (1.0, 1.0, 1.0))

    assert box[0].start == 0 and box[0].stop == 40


def test_an_empty_segmentation_is_refused():
    """Пустая маска — сбой выше по течению, а не нулевая опухоль."""
    with pytest.raises(RuntimeError, match="Empty tumor"):
        roi_bbox(np.zeros((10, 10, 10), dtype=np.float32), (1.0, 1.0, 1.0))


def test_normalisation_maps_the_brain_into_minus_one_to_one():
    """P1/P99 внутри маски, клиппинг, линейно в [-1, 1], фон ноль."""
    rng = np.random.default_rng(0)
    arr = rng.normal(100.0, 20.0, size=(20, 20, 20)).astype(np.float32)
    mask = np.zeros_like(arr, dtype=np.float32)
    mask[5:15, 5:15, 5:15] = 1.0

    out, info = wi_percentile(arr, mask)

    inside = out[mask > 0.5]
    assert inside.min() == pytest.approx(-1.0, abs=1e-5)
    assert inside.max() == pytest.approx(1.0, abs=1e-5)
    assert np.all(out[mask <= 0.5] == 0.0)
    assert info["status"] == "OK" and info["p1"] < info["p99"]


def test_normalisation_refuses_a_brain_mask_that_is_too_small():
    arr = np.ones((10, 10, 10), dtype=np.float32)
    mask = np.zeros_like(arr)
    mask[0, 0, :5] = 1.0

    with pytest.raises(RuntimeError, match="too few brain voxels"):
        wi_percentile(arr, mask)


def test_the_model_takes_four_channels_and_returns_one_logit():
    """Сверка с чекпойнтом: conv0 имеет 4 входа, выход один."""
    pytest.importorskip("monai")
    from vendor.model import build_model

    model = build_model()

    assert model.m.features.conv0.in_channels == 4
    assert model.m.class_layers.out.out_features == 1


def test_the_wrapper_keeps_the_attribute_name_from_the_checkpoint():
    """Ключи state_dict начинаются с `m.`; переименование сломает загрузку."""
    pytest.importorskip("monai")
    from vendor.model import build_model

    assert any(key.startswith("m.") for key in build_model().state_dict())


@pytest.mark.parametrize("name", ["preprocessing.py", "model.py", "PROVENANCE.md"])
def test_the_vendored_drop_is_complete(name):
    """Происхождение обязано ехать вместе с кодом."""
    assert (SERVICE_ROOT / "vendor" / name).is_file()


def test_the_checkpoint_hash_is_recorded_for_the_runtime_check():
    """Сервис сверяет хэш на старте; значение не должно потеряться."""
    provenance = (SERVICE_ROOT / "vendor" / "PROVENANCE.md").read_text(encoding="utf-8")

    assert CHECKPOINT_SHA256 in provenance
