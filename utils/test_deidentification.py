"""Независимая проверка деперсонализации сформированного исследования.

ПМИ, таблица 3, шаг 3: проверить наличие персональных данных в метаданных
исследования, сформированных ПК.

Сканер нарочно НЕ берёт список тегов из configs/dicom_tags.yaml. Иначе тег,
забытый в конфиге, был бы невидим и для анонимизатора, и для проверки —
проверка подтверждала бы сама себя. Список здесь свой, по DICOM PS3.15 E.1.
"""
from pathlib import Path

import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from utils.deidentification import scan_tree


def _dicom(path: Path, **tags):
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
    ds.StudyDate = "20240110"
    for name, value in tags.items():
        setattr(ds, name, value)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)
    return path


def _by_name(report, name):
    return next(t for t in report["tags"] if t["name"] == name)


def test_a_deidentified_tree_has_no_violations(tmp_path):
    _dicom(tmp_path / "sub-001" / "a.dcm", PatientID="sub-001", PatientName="sub-001")
    _dicom(tmp_path / "sub-001" / "b.dcm", PatientID="sub-001", PatientName="sub-001")

    report = scan_tree(tmp_path)

    assert report["files_checked"] == 2
    assert report["violations_total"] == 0


def test_a_surviving_birth_date_is_a_violation(tmp_path):
    _dicom(tmp_path / "sub-001" / "a.dcm", PatientID="sub-001",
           PatientBirthDate="19611025")

    report = scan_tree(tmp_path)

    assert report["violations_total"] == 1
    assert _by_name(report, "PatientBirthDate")["violations"] == 1


def test_a_pseudonym_in_the_patient_id_is_not_a_violation(tmp_path):
    """Именно это ПМИ и требует: идентификатор заменён, а не удалён."""
    _dicom(tmp_path / "sub-007" / "a.dcm", PatientID="sub-007", PatientName="sub-007")

    report = scan_tree(tmp_path)

    assert _by_name(report, "PatientID")["with_value"] == 1
    assert _by_name(report, "PatientID")["violations"] == 0


def test_a_real_hospital_id_is_a_violation(tmp_path):
    _dicom(tmp_path / "sub-001" / "a.dcm", PatientID="HOSP-12345")

    report = scan_tree(tmp_path)

    assert _by_name(report, "PatientID")["violations"] == 1


def test_an_empty_tag_is_not_a_violation(tmp_path):
    """Тег присутствует, но пустой — персональных данных в нём нет."""
    _dicom(tmp_path / "sub-001" / "a.dcm", PatientID="sub-001",
           PatientBirthDate="")

    report = scan_tree(tmp_path)

    assert report["violations_total"] == 0
    assert _by_name(report, "PatientBirthDate")["present"] == 1
    assert _by_name(report, "PatientBirthDate")["with_value"] == 0


def test_institution_and_physician_are_watched(tmp_path):
    _dicom(tmp_path / "sub-001" / "a.dcm", PatientID="sub-001",
           InstitutionName="Городская больница №1",
           ReferringPhysicianName="Петров^Пётр")

    report = scan_tree(tmp_path)

    assert _by_name(report, "InstitutionName")["violations"] == 1
    assert _by_name(report, "ReferringPhysicianName")["violations"] == 1


def test_tags_the_pipeline_keeps_are_not_violations(tmp_path):
    """StudyDate и UID оставлены сознательно — сканер их не считает нарушением."""
    _dicom(tmp_path / "sub-001" / "a.dcm", PatientID="sub-001",
           StudyInstanceUID="1.2.840.1", SeriesDescription="t1_mprage")

    report = scan_tree(tmp_path)

    assert report["violations_total"] == 0


def test_an_empty_tree_is_not_reported_as_passed(tmp_path):
    """Ноль проверенных файлов — это «проверять нечего», а не «всё чисто»."""
    report = scan_tree(tmp_path)

    assert report["files_checked"] == 0
    assert report["checked"] is False


def test_a_tree_with_files_is_marked_as_checked(tmp_path):
    _dicom(tmp_path / "sub-001" / "a.dcm", PatientID="sub-001")

    report = scan_tree(tmp_path)

    assert report["checked"] is True


def test_an_unreadable_file_is_counted_not_hidden(tmp_path):
    _dicom(tmp_path / "sub-001" / "ok.dcm", PatientID="sub-001")
    (tmp_path / "sub-001" / "broken.dcm").write_bytes(b"not a dicom at all")

    report = scan_tree(tmp_path)

    assert report["files_checked"] == 1
    assert report["files_unreadable"] == 1


def test_a_missing_directory_is_not_a_crash(tmp_path):
    report = scan_tree(tmp_path / "absent")

    assert report["checked"] is False
    assert report["files_checked"] == 0


def test_a_sampled_scan_reads_one_file_per_directory(tmp_path):
    for i in range(5):
        _dicom(tmp_path / "sub-001" / "t1" / f"f{i}.dcm", PatientID="sub-001")
    for i in range(5):
        _dicom(tmp_path / "sub-001" / "t2" / f"f{i}.dcm", PatientID="sub-001")

    full = scan_tree(tmp_path)
    sampled = scan_tree(tmp_path, limit_per_dir=1)

    assert full["files_checked"] == 10
    assert full["sampled"] is False
    assert sampled["files_checked"] == 2        # по одному на каталог
    assert sampled["sampled"] is True
    assert sampled["files_per_directory"] == 1


def test_a_sampled_scan_still_finds_a_violation(tmp_path):
    _dicom(tmp_path / "sub-001" / "t1" / "a.dcm", PatientID="sub-001",
           PatientBirthDate="19611025")

    report = scan_tree(tmp_path, limit_per_dir=1)

    assert report["violations_total"] == 1
