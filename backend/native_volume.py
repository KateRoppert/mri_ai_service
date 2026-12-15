"""
Перевод объёмов из пространства атласа в настоящий объём пациента.

Маски очагов живут на атласной сетке — там считаются и сопоставление очагов
между сессиями, и зоны McDonald, и лобарная локализация. Но объём,
измеренный в этом пространстве, равен объёму очага у пациента только пока
регистрация СОХРАНЯЕТ ОБЪЁМ.

`Rigid` сохраняет (поворот и сдвиг), `Affine` — нет. Замерено на sub-238:
переход на `Affine` растянул мозг до 103% объёма шаблона (с 71%), и опухоль
в отчёте выросла с 32.9 до 47.1 см³ при неизменных 95-98 см³ в нативном
пространстве. Для РС это задевает не только отчёт: пороги очага и роста
заданы в мм³ и обязаны применяться к настоящему объёму, иначе у пациента с
крупной головой отфильтруется не то, что у пациента с мелкой.

ЭТОТ МОДУЛЬ НАМЕРЕННО ДУБЛИРУЕТ `scripts/compute_volumes.native_volume_scale`,
а не импортирует его: `backend/` и `scripts/` — независимо разворачиваемые
слои (долгоживущий FastAPI против подпроцесса пайплайна), и перекрёстных
импортов между ними в проекте нет нигде. Это та же причина, по которой
`MIN_LESION_VOLUME_MM3` продублирован в трёх местах. Правило одно и то же —
держать копии в согласии.
"""

import logging
from pathlib import Path
from typing import Tuple, Union

import nibabel as nib
import numpy as np

logger = logging.getLogger(__name__)

#: Суффиксы атласных масок, у которых есть нативный близнец от этапа 07.
#: `_segmask_labels` читает лонгитюд РС, `_segmask` — всё остальное; нативная
#: маска у них общая, обе происходят из одной сегментации.
_MASK_SUFFIXES = ("_segmask_labels.nii.gz", "_segmask.nii.gz")


def _transform_determinant(mask_path: Path):
    """Масштаб объёма из самой трансформации этапа 05, или None.

    ПОЧЕМУ ЭТО ЛУЧШЕ СРАВНЕНИЯ МАСОК. Определитель линейной части — точный
    множитель объёма: ровно 1.0 для жёсткой регистрации и настоящий масштаб
    для аффинной. Отношение объёмов атласной и нативной масок даёт то же
    число лишь приблизительно, потому что несёт ещё и разницу интерполяции:
    на ГБМ расхождение 0.2%, но на мелких очагах РС доходило до 3%. Поправка
    в 3% там, где исправлять нечего, сдвинула бы все уже измеренные объёмы.

    Имя файла идёт по ОПОРНОЙ модальности, а не по модальности маски: у ГБМ
    маска `..._t1c_segmask.nii.gz`, а трансформация
    `..._t1_to_atlas.mat`. Поэтому файл ищется, а не собирается из имени.
    """
    parts = mask_path.resolve().parts
    try:
        seg_index = len(parts) - 1 - parts[::-1].index("segmentation")
    except ValueError:
        return None
    run_root = Path(*parts[:seg_index])
    subject = next((p for p in parts if p.startswith("sub-")), None)
    session = next((p for p in parts if p.startswith("ses-")), None)
    if not subject or not session:
        return None

    found = sorted((run_root / "transformations" / subject / session / "anat")
                   .glob("*_to_atlas.mat")) if run_root.is_dir() else []
    if not found:
        return None
    try:
        from scipy.io import loadmat

        content = loadmat(str(found[0]))
        key = next(k for k in content if k.startswith("AffineTransform"))
        matrix = np.asarray(content[key]).ravel()[:9].reshape(3, 3)
        determinant = abs(float(np.linalg.det(matrix)))
    except Exception as exc:  # noqa: BLE001 — откат на сравнение масок
        logger.warning("Не удалось прочитать %s: %s", found[0].name, exc)
        return None
    return determinant if determinant > 0 else None


def native_volume_scale(mask_path: Union[str, Path]) -> Tuple[float, str]:
    """Во сколько раз атласные объёмы отличаются от настоящих.

    Множитель считается по ПОЛНОЙ маске в обоих пространствах: это свойство
    преобразования, а не набора классов. Поделив подмножество (например ядро
    опухоли без отёка) на полный нативный объём, получили бы отношение
    «всё к подмножеству» — на живом пациенте это дало 3.06 вместо 0.97.

    Опорная модальность зашита в имя маски (`..._t1_segmask_labels.nii.gz`
    у РС, `..._t1c_segmask.nii.gz` у ГБМ), и соседний
    `..._segmask_native_<модальность>.nii.gz` — она же в геометрии пациента.
    Нативные маски других модальностей лежат на своих сетках и дали бы
    другой объём.

    Returns:
        `(множитель, "native")`, либо `(1.0, "atlas")` — когда нативной маски
        нет, она не читается или пуста. Пустая означает сбой этапа 07, а не
        отсутствие очагов: множитель 0 обнулил бы все объёмы разом.
    """
    mask_path = Path(mask_path)

    # Сначала — точный множитель из трансформации. Сравнение масок остаётся
    # запасным путём: у данных, пришедших из Kappa, каталога трансформаций нет.
    determinant = _transform_determinant(mask_path)
    if determinant is not None:
        return determinant, "transform"

    name = mask_path.name

    suffix = next((s for s in _MASK_SUFFIXES if name.endswith(s)), None)
    if suffix is None:
        return 1.0, "atlas"

    stem = name[: -len(suffix)]
    modality = stem.rsplit("_", 1)[-1]
    native = mask_path.parent / f"{stem}_segmask_native_{modality}.nii.gz"
    if not native.is_file():
        return 1.0, "atlas"

    try:
        atlas_mm3 = _lesion_volume_mm3(mask_path)
        native_mm3 = _lesion_volume_mm3(native)
    except Exception as exc:  # noqa: BLE001 — отчёт важнее точной причины
        logger.warning("Не удалось сверить объём с %s: %s", native.name, exc)
        return 1.0, "atlas"

    if atlas_mm3 <= 0 or native_mm3 <= 0:
        return 1.0, "atlas"
    return native_mm3 / atlas_mm3, "native"


def _lesion_volume_mm3(path: Path) -> float:
    """Объём ненулевых вокселей маски в мм³ (сетка может быть анизотропной)."""
    img = nib.load(str(path))
    voxels = float((np.asarray(img.dataobj) > 0).sum())
    return voxels * float(np.prod(np.abs(img.header.get_zooms()[:3])))
