"""Проверка корректности входных DICOM-файлов.

ПМИ, таблица 19: при подаче повреждённого файла должно быть сформировано
сообщение об ошибке или несоответствии, повреждённые данные дальше не
обрабатываются, а корректные файлы обрабатываются штатно.

Почему это вообще нужно отдельной проверкой: is_dicom_file доверяет
расширению .dcm не читая файл (сознательный быстрый путь, KI-029), а
pydicom с force=True читает и мусор, отдавая датасет без тегов. Ни то,
ни другое само ошибку не даёт.
"""
import os
from pathlib import Path

from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import (
    ExplicitVRLittleEndian,
    JPEG2000Lossless,
    MRImageStorage,
    generate_uid,
)

from utils.dicom_validation import validate_dicom_file

ROWS = COLS = 64
BITS = 16
PIXEL_BYTES = ROWS * COLS * BITS // 8


def _write_dicom(path: Path, *, modality="MR", geometry=True, sop=True,
                 series_uid=True, transfer_syntax=ExplicitVRLittleEndian,
                 with_pixels=True):
    """Минимальный валидный MR-файл, при желании с изъятой частью тегов."""
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = transfer_syntax
    meta.ImplementationClassUID = generate_uid()

    ds = Dataset()
    ds.file_meta = meta
    ds.PatientID = "TEST"
    if sop:
        ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    if modality is not None:
        ds.Modality = modality
    if series_uid:
        ds.SeriesInstanceUID = generate_uid()
    if geometry:
        ds.Rows = ROWS
        ds.Columns = COLS
        ds.BitsAllocated = BITS
        ds.BitsStored = BITS
        ds.HighBit = BITS - 1
        ds.SamplesPerPixel = 1
        ds.PixelRepresentation = 0
        ds.PhotometricInterpretation = "MONOCHROME2"
    if with_pixels:
        ds.PixelData = b"\x00" * PIXEL_BYTES

    ds.save_as(str(path), enforce_file_format=True)
    return path


# --- корректный файл --------------------------------------------------------

def test_a_valid_mr_file_passes(tmp_path):
    path = _write_dicom(tmp_path / "ok.dcm")

    assert validate_dicom_file(path) is None


# --- не DICOM ---------------------------------------------------------------

def test_random_bytes_named_dcm_are_refused(tmp_path):
    """Именно этот случай проходит отбор по расширению."""
    path = tmp_path / "garbage.dcm"
    path.write_bytes(os.urandom(50000))

    reason = validate_dicom_file(path)
    assert reason is not None
    assert "не является DICOM" in reason


def test_a_file_without_the_dicm_prefix_is_refused(tmp_path):
    path = _write_dicom(tmp_path / "no_magic.dcm")
    data = bytearray(path.read_bytes())
    data[128:132] = b"XXXX"
    path.write_bytes(bytes(data))

    reason = validate_dicom_file(path)
    assert reason is not None
    assert "не является DICOM" in reason


# --- повреждённый заголовок -------------------------------------------------

def test_a_missing_identification_tag_is_named(tmp_path):
    path = _write_dicom(tmp_path / "no_sop.dcm", sop=False)

    reason = validate_dicom_file(path)
    assert "Повреждён заголовок DICOM" in reason
    assert "SOPClassUID" in reason


def test_missing_geometry_is_named(tmp_path):
    """Обрезание в середине заголовка уносит Rows/Columns/BitsAllocated."""
    path = _write_dicom(tmp_path / "no_geometry.dcm", geometry=False,
                        with_pixels=False)

    reason = validate_dicom_file(path)
    assert "Повреждён заголовок DICOM" in reason
    assert "Rows" in reason and "Columns" in reason


# --- несоответствие ---------------------------------------------------------

def test_a_non_mr_modality_is_a_mismatch_not_a_corruption(tmp_path):
    """Таблица 19 различает ошибку и несоответствие — это второе."""
    path = _write_dicom(tmp_path / "ct.dcm", modality="CT")

    reason = validate_dicom_file(path)
    assert "Неподходящая модальность" in reason
    assert "CT" in reason
    assert "Повреждён" not in reason


def test_cr_passes_when_the_caller_names_it_acceptable(tmp_path):
    """Туберкулёз принимает CR/DX. По умолчанию по-прежнему ждётся MR."""
    path = _write_dicom(tmp_path / "cr.dcm", modality="CR")

    assert validate_dicom_file(path, allowed_modalities={"CR", "DX"}) is None
    assert validate_dicom_file(path) is not None


# --- обрезанные пиксельные данные -------------------------------------------

def test_pixel_data_shorter_than_the_header_promises(tmp_path):
    """Заголовок цел, пиксели обрезаны: stop_before_pixels этого не видит."""
    path = _write_dicom(tmp_path / "short.dcm")
    full = path.read_bytes()
    # Заголовок остаётся целиком, срезаем только хвост пиксельных данных.
    path.write_bytes(full[: len(full) - PIXEL_BYTES // 2])

    reason = validate_dicom_file(path)
    assert "обрезан" in reason


def test_a_compressed_file_is_not_called_truncated(tmp_path):
    """Сжатые пиксели законно короче несжатого размера — не ложная тревога.

    Файл заведомо меньше несжатого объёма (64x64x16 бит = 8192 байта), и
    только признак сжатия удерживает проверку от срабатывания.
    """
    path = _write_dicom(tmp_path / "compressed.dcm",
                        transfer_syntax=JPEG2000Lossless, with_pixels=False)

    assert path.stat().st_size < PIXEL_BYTES
    assert validate_dicom_file(path) is None


# --- устойчивость -----------------------------------------------------------

def test_an_unreadable_path_is_a_reason_not_a_crash(tmp_path):
    reason = validate_dicom_file(tmp_path / "does_not_exist.dcm")

    assert reason is not None
