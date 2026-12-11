"""Деперсонализация копий DICOM (ПМИ, таблица 3).

Проверка требует, чтобы персональные данные были «заменены
деперсонализированным идентификатором», а исходные ФИО и дата рождения
отсутствовали. Отсюда два разных действия над тегом: `pseudonym` пишет
в тег `sub-XXX`, `strip` удаляет тег и не кладёт его в ключ.

Замер по 549 реальным пациентам показал, что в клинических данных
заполнены ещё 14 идентифицирующих тегов помимо снимавшихся пяти — в том
числе дата рождения у 257 пациентов. Последний тест пинит рабочий конфиг,
чтобы это не вернулось.
"""
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml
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


meta_mod = _load_module("metadata_extractor.py", "metadata_extractor_anon")
MetadataExtractor = meta_mod.MetadataExtractor

import logging

LOGGER = logging.getLogger("test_dicom_anonymization")

# Конфиг, покрывающий все четыре действия над тегом.
CONFIG = yaml.safe_load("""
identification:
  PatientID:          ["0010", "0020", true,  "pseudonym"]
  PatientName:        ["0010", "0010", false, "pseudonym"]
  PatientSex:         ["0010", "0040", false, "remove"]
  PatientBirthDate:   ["0010", "0030", false, "strip"]
  InstitutionName:    ["0008", "0080", false, "strip"]
  StudyInstanceUID:   ["0020", "000D", true,  "keep"]
  StudyDate:          ["0008", "0020", false, "keep"]
  SeriesDescription:  ["0008", "103E", false, "keep"]
  PatientAge:         ["0010", "1010", false, true]
  Manufacturer:       ["0008", "0070", false, false]
""")


def _dicom(path: Path):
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
    ds.PatientID = "HOSP-12345"
    ds.PatientName = "Иванов^Иван^Иванович"
    ds.PatientSex = "M"
    ds.PatientBirthDate = "19611025"
    ds.PatientAge = "063Y"
    ds.InstitutionName = "Городская больница №1"
    ds.StudyInstanceUID = "1.2.840.113619.2.1.1"
    ds.StudyDate = "20240110"
    ds.SeriesDescription = "t1_mprage_sag"
    ds.Manufacturer = "SIEMENS"
    ds.save_as(str(path), enforce_file_format=True)
    return ds


@pytest.fixture
def extractor():
    return MetadataExtractor(CONFIG, LOGGER)


# --- что происходит со снимком ---------------------------------------------

def test_the_patient_id_is_replaced_by_the_pseudonym(tmp_path, extractor):
    """ПМИ ждёт замены на деперсонализированный идентификатор, не пустоты."""
    ds = _dicom(tmp_path / "in.dcm")

    extractor.anonymize_dicom(ds, pseudonym="sub-001")

    assert str(ds.PatientID) == "sub-001"
    assert str(ds.PatientName) == "sub-001"


def test_the_birth_date_is_gone(tmp_path, extractor):
    ds = _dicom(tmp_path / "in.dcm")

    extractor.anonymize_dicom(ds, pseudonym="sub-001")

    assert (0x0010, 0x0030) not in ds
    assert (0x0008, 0x0080) not in ds        # InstitutionName


def test_tags_the_pipeline_needs_survive(tmp_path, extractor):
    """Без них ломаются дедупликация выгрузки и группировка сессий."""
    ds = _dicom(tmp_path / "in.dcm")

    extractor.anonymize_dicom(ds, pseudonym="sub-001")

    assert str(ds.StudyInstanceUID) == "1.2.840.113619.2.1.1"
    assert str(ds.StudyDate) == "20240110"
    assert str(ds.SeriesDescription) == "t1_mprage_sag"
    assert str(ds.Manufacturer) == "SIEMENS"


def test_a_legacy_boolean_still_removes(tmp_path, extractor):
    """Старая запись true в конфиге должна работать как раньше."""
    ds = _dicom(tmp_path / "in.dcm")

    extractor.anonymize_dicom(ds, pseudonym="sub-001")

    assert (0x0010, 0x1010) not in ds        # PatientAge, задан как true
    assert (0x0010, 0x0040) not in ds        # PatientSex, задан как "remove"


def test_without_a_pseudonym_the_tag_is_removed(tmp_path, extractor):
    """Подстраховка: лучше пустой тег, чем оставленный настоящий ID."""
    ds = _dicom(tmp_path / "in.dcm")

    extractor.anonymize_dicom(ds)

    assert (0x0010, 0x0020) not in ds


def test_the_report_names_what_was_done(tmp_path, extractor):
    ds = _dicom(tmp_path / "in.dcm")

    changed = extractor.anonymize_dicom(ds, pseudonym="sub-001")

    assert "PatientBirthDate" in changed
    assert "PatientID" in changed
    assert "StudyDate" not in changed


# --- что попадает в ключ ----------------------------------------------------

def test_stripped_tags_do_not_enter_the_key(tmp_path, extractor):
    """Ключ и без того хранит ФИО — расширять его дату рождения незачем."""
    path = tmp_path / "in.dcm"
    _dicom(path)

    metadata = extractor.extract_metadata(path)

    assert "PatientBirthDate" not in metadata["identification"]
    assert "InstitutionName" not in metadata["identification"]


def test_the_key_still_holds_what_matching_needs(tmp_path, extractor):
    path = tmp_path / "in.dcm"
    _dicom(path)

    metadata = extractor.extract_metadata(path)
    ident = metadata["identification"]

    assert ident["PatientID"] == "HOSP-12345"
    assert ident["StudyInstanceUID"] == "1.2.840.113619.2.1.1"
    assert ident["PatientAge"] == "063Y"      # remove: из снимка убран, в ключе есть


# --- рабочий конфиг ---------------------------------------------------------

def test_the_working_config_covers_what_the_survey_found():
    """Пины по замеру 549 пациентов: это не должно вернуться молча."""
    config = yaml.safe_load(
        (PROJ_ROOT / "configs" / "dicom_tags.yaml").read_text(encoding="utf-8"))

    actions = {}
    for section in config.values():
        if not isinstance(section, dict):
            continue
        for tag_name, info in section.items():
            if isinstance(info, list) and len(info) > 3:
                actions[tag_name] = info[3]

    # Прямые идентификаторы пациента — заменяются
    assert actions.get("PatientID") == "pseudonym"
    assert actions.get("PatientName") == "pseudonym"

    # Заполнены в клинических данных и обязаны уходить
    for tag in ("PatientBirthDate", "AccessionNumber", "InstitutionName",
                "InstitutionAddress", "IssuerOfPatientID",
                "ReferringPhysicianName", "PerformingPhysicianName",
                "OperatorsName", "RequestingPhysician",
                "RequestedProcedureDescription", "CurrentPatientLocation",
                "PatientComments", "OtherPatientIDs", "PhysiciansOfRecord"):
        assert actions.get(tag) in ("strip", "remove", True), f"{tag} не снимается"

    # Нужны пайплайну — остаются
    for tag in ("StudyInstanceUID", "SeriesInstanceUID", "StudyDate",
                "SeriesDescription", "Modality"):
        assert actions.get(tag) in ("keep", False), f"{tag} не должен сниматься"
