"""DICOM рентгенограммы -> изображение, пригодное для модели.

Три места, где легко молча потерять качество, и поэтому они здесь явные:

* VOI LUT. Рентгеновский снимок хранится в сыром диапазоне детектора, а
  то, что видит врач, получается применением окна из тега. Без него
  картинка выходит плоской и тёмной, и модель смотрит не на то, что
  смотрел бы человек.
* MONOCHROME1. У части аппаратов ноль означает белый, то есть снимок
  инвертирован относительно привычного. Пропустить это — подать модели
  негатив.
* Разрядность. Детектор отдаёт 12-16 бит, модель ждёт 8. Нормировка
  делается по фактическому диапазону кадра, а не по теоретическому
  максимуму разрядности: иначе снимок с узкой гистограммой станет
  почти чёрным.
"""
from pathlib import Path
from typing import Union

import numpy as np
import pydicom
from PIL import Image
from pydicom.pixel_data_handlers.util import apply_voi_lut


def dicom_to_pil(path: Union[str, Path]) -> Image.Image:
    """Кадр DICOM как RGB-изображение в 8 битах."""
    dataset = pydicom.dcmread(str(path))

    try:
        pixels = apply_voi_lut(dataset.pixel_array, dataset)
    except Exception:
        # Окна в теге может не быть или оно может быть битым — тогда
        # работаем с сырым кадром, но не молча.
        pixels = dataset.pixel_array

    if str(getattr(dataset, "PhotometricInterpretation", "")).strip() == "MONOCHROME1":
        pixels = np.max(pixels) - pixels

    pixels = pixels.astype(np.float32)
    low, high = float(np.min(pixels)), float(np.max(pixels))
    if high > low:
        pixels = (pixels - low) / (high - low)
    else:
        pixels = np.zeros_like(pixels)

    image = Image.fromarray((pixels * 255).astype(np.uint8))
    return image.convert("RGB")


def describe(path: Union[str, Path]) -> dict:
    """Паспорт снимка: по нему видно, с какого аппарата он пришёл."""
    dataset = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
    return {
        "modality": str(getattr(dataset, "Modality", "") or ""),
        "manufacturer": str(getattr(dataset, "Manufacturer", "") or ""),
        "rows": int(getattr(dataset, "Rows", 0) or 0),
        "columns": int(getattr(dataset, "Columns", 0) or 0),
        "photometric": str(getattr(dataset, "PhotometricInterpretation", "") or ""),
    }
