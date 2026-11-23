"""Этап 01 и некорректные входные данные.

ПМИ, таблица 19: повреждённый файл получает сообщение об ошибке, дальше не
обрабатывается, а корректные файлы серии обрабатываются штатно.

Отдельно проверяется сцепка с существующей проверкой числа срезов: она
сравнивает количество файлов source и target, и если выбросить битый файл
молча, она объявит это расхождением у каждого такого пациента.
"""
import importlib.util
import json
import logging
import os
import sys
from pathlib import Path

from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

PROJ_ROOT = Path(__file__).parent
SCRIPTS_DIR = PROJ_ROOT / "scripts"

sys.path.insert(0, str(PROJ_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))


def _load_module(filename: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


stage01 = _load_module("01_reorganize_folders.py", "reorganize_folders_corrupted")
FileOrganizer = stage01.FileOrganizer

ROWS = COLS = 32
BITS = 16


def _valid_dicom(path: Path):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()

    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "MR"
    ds.SeriesInstanceUID = "1.2.3.4.5"
    ds.PatientID = "TEST"
    ds.Rows = ROWS
    ds.Columns = COLS
    ds.BitsAllocated = BITS
    ds.BitsStored = BITS
    ds.HighBit = BITS - 1
    ds.SamplesPerPixel = 1
    ds.PixelRepresentation = 0
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelData = b"\x00" * (ROWS * COLS * BITS // 8)
    ds.save_as(str(path), enforce_file_format=True)
    return path


def _garbage_dicom(path: Path):
    """Файл с расширением .dcm и мусором внутри — отбор по имени его пропускает."""
    path.write_bytes(os.urandom(20000))
    return path


def _organizer(tmp_path):
    return FileOrganizer(tmp_path / "bids", logging.getLogger("test_stage01_corrupted"))


def _series(tmp_path, valid=2, garbage=0):
    source = tmp_path / "series"
    source.mkdir(parents=True, exist_ok=True)
    for i in range(valid):
        _valid_dicom(source / f"ok_{i}.dcm")
    for i in range(garbage):
        _garbage_dicom(source / f"broken_{i}.dcm")
    return source


def test_only_the_valid_files_of_a_series_are_copied(tmp_path):
    organizer = _organizer(tmp_path)
    source = _series(tmp_path, valid=2, garbage=1)
    target = tmp_path / "bids" / "sub-001" / "ses-001" / "anat"
    target.mkdir(parents=True)

    copied = organizer.copy_series(source, target, "sub-001", "ses-001", "t1")

    assert copied == 2
    assert len(list(target.glob("*.dcm"))) == 2


def test_a_rejected_file_is_recorded_with_its_reason(tmp_path):
    organizer = _organizer(tmp_path)
    source = _series(tmp_path, valid=2, garbage=1)
    target = tmp_path / "bids" / "sub-001" / "ses-001" / "anat"
    target.mkdir(parents=True)

    organizer.copy_series(source, target, "sub-001", "ses-001", "t1")

    assert len(organizer.rejected_files) == 1
    entry = organizer.rejected_files[0]
    assert entry["patient_id"] == "sub-001"
    assert entry["session_id"] == "ses-001"
    assert entry["modality"] == "t1"
    assert entry["file"] == "broken_0.dcm"
    assert "не является DICOM" in entry["reason"]


def test_a_deliberate_rejection_is_not_a_slice_count_mismatch(tmp_path):
    """Иначе проверка числа срезов ругалась бы на каждого такого пациента."""
    organizer = _organizer(tmp_path)
    source = _series(tmp_path, valid=2, garbage=1)
    target = tmp_path / "bids" / "sub-001" / "ses-001" / "anat"
    target.mkdir(parents=True)

    organizer.copy_series(source, target, "sub-001", "ses-001", "t1")
    passed = organizer.validate_copy(source, target, "sub-001", "ses-001", "t1")

    assert passed is True
    assert organizer.validation_failed == []


def test_a_real_slice_count_mismatch_is_still_caught(tmp_path):
    """Ослабление касается только отклонённых файлов, а не самой проверки."""
    organizer = _organizer(tmp_path)
    source = _series(tmp_path, valid=3)
    target = tmp_path / "bids" / "sub-001" / "ses-001" / "anat"
    target.mkdir(parents=True)

    organizer.copy_series(source, target, "sub-001", "ses-001", "t1")
    next(target.glob("*.dcm")).unlink()            # файл потерялся после копирования
    passed = organizer.validate_copy(source, target, "sub-001", "ses-001", "t1")

    assert passed is False
    assert len(organizer.validation_failed) == 1


def test_a_series_of_only_broken_files_copies_nothing(tmp_path):
    organizer = _organizer(tmp_path)
    source = _series(tmp_path, valid=0, garbage=2)
    target = tmp_path / "bids" / "sub-001" / "ses-001" / "anat"
    target.mkdir(parents=True)

    copied = organizer.copy_series(source, target, "sub-001", "ses-001", "t1")

    assert copied == 0
    assert len(organizer.rejected_files) == 2


def test_the_report_lists_every_rejected_file(tmp_path):
    rejected = [
        {"patient_id": "sub-001", "session_id": "ses-001", "modality": "t1",
         "file": "broken_0.dcm", "path": "/in/broken_0.dcm",
         "reason": "Файл не является DICOM: отсутствует префикс DICM или метаинформация файла"},
    ]
    output_dir = tmp_path / "bids_organized"
    output_dir.mkdir()

    path = stage01.save_validation_errors_report(rejected, output_dir)

    assert path.name == "01_validation_errors.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["stage"] == "01_reorganize_folders"
    assert report["total_rejected"] == 1
    assert report["rejected_files"][0]["file"] == "broken_0.dcm"


def test_no_rejections_still_writes_a_report(tmp_path):
    """Пустой отчёт — это утверждение «проверка прошла», а не отсутствие проверки."""
    output_dir = tmp_path / "bids_organized"
    output_dir.mkdir()

    path = stage01.save_validation_errors_report([], output_dir)

    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["total_rejected"] == 0
    assert report["rejected_files"] == []
