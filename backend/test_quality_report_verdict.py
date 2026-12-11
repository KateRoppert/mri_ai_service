"""Поля заключения в ответе API отчётов о качестве.

Отчёты, посчитанные до появления этих полей, лежат на диске у каждого
прошлого прогона — открытие такого прогона не должно падать на валидации.
"""
import pytest
from pydantic import ValidationError

from models import QualityReportResponse

_METRICS = {
    "snr": 9.1, "cnr": 4.8, "efc": 0.8, "fber": 70.0,
    "gradient_sharpness": 7000.0, "voxel_anisotropy": 1.02,
    "intensity_variance": 17000.0, "coefficient_of_variation": 0.4,
}


def _report(**extra):
    base = {
        "file": "sub-001_ses-001_t1_quality.json",
        "patient_id": "sub-001",
        "modality": "t1",
        "quality_score": 42.0,
        "quality_category": "POOR",
        "quality_category_ru": "Плохое",
        "metrics": _METRICS,
    }
    base.update(extra)
    return base


def test_an_old_report_without_a_verdict_still_validates():
    model = QualityReportResponse(**_report())

    assert model.suitable is None
    assert model.conclusion == ""
    assert model.recommendation == ""


def test_a_verdict_reaches_the_client():
    model = QualityReportResponse(**_report(
        suitable=False,
        conclusion="Не пригодно для дальнейшего анализа",
        recommendation="Рекомендовано повторное исследование. "
                       "Наихудшие показатели: соотношение сигнал/шум (SNR)",
    ))

    assert model.suitable is False
    assert "повторное исследование" in model.recommendation


def test_a_suitable_report_carries_no_recommendation():
    model = QualityReportResponse(**_report(
        quality_score=88.0,
        quality_category="GOOD",
        quality_category_ru="Хорошее",
        suitable=True,
        conclusion="Пригодно для дальнейшего анализа",
        recommendation="",
    ))

    assert model.suitable is True
    assert model.recommendation == ""


def test_a_report_without_metrics_is_still_refused():
    """Ослабление касается только полей заключения, не самих показателей."""
    broken = _report()
    del broken["metrics"]

    with pytest.raises(ValidationError):
        QualityReportResponse(**broken)
