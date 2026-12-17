"""Реестр типов поражений: набор этапов, карта модальностей, выгрузка.

Эти три вопроса раньше решались по-разному в разных местах — зашитыми
константами в этапах и проверкой `kappa_labels` по месту. Модуль собирает их
в одно место, чтобы добавление типа поражения не требовало правок в полудюжине
файлов.
"""
import pytest

from utils.lesion_type_registry import (
    dicom_modality_map,
    known_lesion_types,
    pipeline_stages,
    uploads_to_kappa,
)

FULL_MRI_PIPELINE = [1, 3, 4, 5, 6, 7, 8]


def test_tuberculosis_runs_three_stages():
    """Рентгенограмме не нужны ни оценка качества, ни регистрация в атлас."""
    assert pipeline_stages("tuberculosis") == [1, 3, 6]


@pytest.mark.parametrize("lesion_type", ["glioblastoma", "multiple_sclerosis"])
def test_mri_types_keep_the_full_pipeline_and_only_gbm_supports_mgmt(lesion_type):
    optional_stages = [9] if lesion_type == "glioblastoma" else []
    assert pipeline_stages(lesion_type) == FULL_MRI_PIPELINE + optional_stages


def test_modality_map_only_for_tuberculosis():
    """У рентгенограмм SeriesDescription пуст, модальность берётся из тега."""
    assert dicom_modality_map("tuberculosis") == {"CR": "cxr", "DX": "cxr"}
    assert dicom_modality_map("glioblastoma") == {}


def test_tuberculosis_does_not_upload():
    assert uploads_to_kappa("tuberculosis") is False
    assert uploads_to_kappa("glioblastoma") is True


def test_known_types_include_tuberculosis_and_the_mri_diseases():
    """CLI choices come from this list, so a new disease is accepted without an edit in every stage."""
    names = known_lesion_types()
    assert "tuberculosis" in names
    assert "glioblastoma" in names
    assert "multiple_sclerosis" in names


def test_unknown_lesion_type_is_refused():
    """Молча вернуть умолчание значит прогнать данные не по тому конвейеру."""
    with pytest.raises(KeyError) as excinfo:
        pipeline_stages("osteosarcoma")
    assert "tuberculosis" in str(excinfo.value)
