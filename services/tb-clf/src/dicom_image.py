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


def nifti_to_pil(path: Union[str, Path]) -> Image.Image:
    """Срез NIfTI как RGB в 8 битах, с той же нормировкой, что у DICOM.

    Рентгенограмма двумерная. Если в файле всё же объём, берётся средний
    срез: сервис классифицирует один кадр, а не стопку.
    """
    import nibabel as nib

    data = np.squeeze(np.asanyarray(nib.load(str(path)).dataobj)).astype(np.float32)
    # dcm2niix writes a 2D radiograph with columns on the first axis, a
    # quarter turn clockwise from DICOM pixel_array (rows first). The head
    # was trained on pixel_array. One counter-clockwise turn puts the rows
    # back; on the Samsung demo pair this is pixel-identical to the DICOM.
    flat = data.ndim == 2
    if data.ndim == 3:
        data = data[:, :, data.shape[2] // 2]
    if data.ndim != 2:
        raise ValueError(f"radiograph must be 2D after squeeze, got shape {data.shape}")
    if flat:
        data = np.rot90(data, 1)

    low, high = float(np.min(data)), float(np.max(data))
    if high > low:
        data = (data - low) / (high - low)
    else:
        data = np.zeros_like(data)
    image = Image.fromarray((data * 255).astype(np.uint8))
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
