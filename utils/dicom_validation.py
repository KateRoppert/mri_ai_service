"""Input DICOM validation for stage 01 (acceptance protocol, table 19).

Why this is a separate check and not part of `is_dicom_file`:

* `is_dicom_file` trusts the `.dcm` extension without reading the file — a
  deliberate fast path (KI-029), since real clinical exports also come
  extensionless and reading every candidate would cost I/O on discovery.
  A file named `broken.dcm` therefore reaches the pipeline unexamined.
* Everywhere stage 01 reads DICOM it passes `force=True`, which makes
  pydicom accept random bytes and hand back a dataset with no tags at all,
  instead of raising. Measured on deliberately corrupted files: random
  bytes and a file with the `DICM` prefix overwritten both read
  "successfully" under force=True.
* A file truncated mid-transfer reads fine with `stop_before_pixels=True`,
  because pydicom never reaches the missing pixel data. Its series would be
  classified as valid and only break later, at conversion.

So neither path reports a corrupted file as such. These checks do, from the
header alone: no pixel data is read, so validating every file of a series
costs one lightweight read each.
"""
from pathlib import Path
from typing import Iterable, Optional, Union

import pydicom
from pydicom.errors import InvalidDicomError

# Tags without which a file cannot be identified or routed.
_IDENTIFICATION_TAGS = ("SOPClassUID", "Modality", "SeriesInstanceUID")

# Tags without which the image cannot be read as an image. Truncation that
# cuts into the header loses these first — measured on a file cut to 2 KB of
# 167 KB: identification survived, geometry did not.
_GEOMETRY_TAGS = ("Rows", "Columns", "BitsAllocated")

_EXPECTED_MODALITY = "MR"

NOT_DICOM = ("Файл не является DICOM: отсутствует префикс DICM "
             "или метаинформация файла")
TRUNCATED = "Файл обрезан: пиксельные данные короче заявленного в заголовке"


def validate_dicom_file(
    path: Union[str, Path],
    allowed_modalities: Optional[Iterable[str]] = None,
) -> Optional[str]:
    """Reason the file is unusable, or None when it is fine.

    The reason is operator-facing Russian text: it goes into the run's
    validation report and into the interface as is.

    `allowed_modalities` defaults to MR, which is every brain-MRI disease.
    A disease whose DICOM tags are not MR (chest radiographs: CR and DX)
    passes its own set; leaving the default would refuse every one of its
    files as the wrong modality and the run would copy nothing.
    """
    path = Path(path)
    try:
        # force=False on purpose: InvalidDicomError is the signal here, and
        # force=True is exactly what hides it.
        dataset = pydicom.dcmread(str(path), stop_before_pixels=True, force=False)
    except InvalidDicomError:
        return NOT_DICOM
    except OSError as exc:
        return f"Файл не читается: {exc.strerror or type(exc).__name__}"
    except Exception as exc:  # noqa: BLE001 — pydicom raises various on garbage
        return f"Файл не читается как DICOM: {type(exc).__name__}"

    missing = [tag for tag in _IDENTIFICATION_TAGS if not getattr(dataset, tag, None)]
    if missing:
        return _corrupt_header(missing)

    allowed = {
        str(item).strip().upper()
        for item in (allowed_modalities or (_EXPECTED_MODALITY,))
    }
    modality = str(dataset.Modality).strip().upper()
    if modality not in allowed:
        expected = ", ".join(sorted(allowed))
        return (f"Неподходящая модальность: ожидается {expected}, "
                f"получено {modality}")

    missing_geometry = [tag for tag in _GEOMETRY_TAGS
                        if getattr(dataset, tag, None) is None]
    if missing_geometry:
        return _corrupt_header(missing_geometry)

    if _is_truncated(path, dataset):
        return TRUNCATED

    return None


def _corrupt_header(missing) -> str:
    return ("Повреждён заголовок DICOM: отсутствуют обязательные теги — "
            + ", ".join(missing))


def _is_truncated(path: Path, dataset) -> bool:
    """True when the file is smaller than its uncompressed pixel data alone.

    Judged from the header and the file size, without reading pixels. The
    comparison deliberately ignores the header's own size, which makes the
    test one-sided: a valid file is always larger than its pixel data, so
    this cannot produce a false positive. A compressed transfer syntax is
    legitimately shorter and is skipped.
    """
    transfer_syntax = getattr(dataset.file_meta, "TransferSyntaxUID", None)
    if transfer_syntax is None or transfer_syntax.is_compressed:
        return False

    try:
        expected = (
            int(dataset.Rows)
            * int(dataset.Columns)
            * (int(dataset.BitsAllocated) // 8)
            * int(getattr(dataset, "SamplesPerPixel", 1) or 1)
            * int(getattr(dataset, "NumberOfFrames", 1) or 1)
        )
    except (TypeError, ValueError):
        return False
    if expected <= 0:
        return False

    try:
        actual = path.stat().st_size
    except OSError:
        return False
    return actual < expected
