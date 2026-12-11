"""Заключение о пригодности снимка и рекомендация о повторной съёмке.

ПМИ, таблица 6, шаг 3: в отчёте должны быть показатели и итоговое заключение
о пригодности изображения. Таблица 2, проверка 4: при низком качестве должна
быть сформирована рекомендация о повторном исследовании.
"""
import importlib.util
import sys
from pathlib import Path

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


quality_mod = _load_module("04_assess_quality.py", "quality_assessor_verdict")
quality_verdict = quality_mod.quality_verdict


def test_poor_quality_is_not_suitable_and_asks_for_a_repeat():
    verdict = quality_verdict("POOR", {"snr": 0.1, "cnr": 0.2, "efc": 1.0})

    assert verdict["suitable"] is False
    assert "Не пригодно" in verdict["conclusion"]
    assert "повторное исследование" in verdict["recommendation"]


def test_good_quality_is_suitable_and_asks_for_nothing():
    verdict = quality_verdict("GOOD", {"snr": 1.0, "cnr": 1.0})

    assert verdict["suitable"] is True
    assert "Пригодно" in verdict["conclusion"]
    assert verdict["recommendation"] == ""


def test_acceptable_quality_is_still_suitable():
    """Приемлемое — это пригодно: повторять съёмку не из-за чего."""
    verdict = quality_verdict("ACCEPTABLE", {"snr": 0.6, "cnr": 0.55})

    assert verdict["suitable"] is True
    assert verdict["recommendation"] == ""


def test_the_recommendation_names_the_worst_metrics_in_russian():
    verdict = quality_verdict("POOR", {
        "snr": 0.05,                      # худший
        "coefficient_of_variation": 0.2,  # второй
        "fber": 0.4,                      # третий
        "cnr": 1.0,                       # в норме, называть нечего
    })

    text = verdict["recommendation"]
    assert "сигнал/шум" in text
    assert "коэффициент вариации" in text
    assert "контраст/шум" not in text
    # Порядок: от самого просевшего показателя к менее просевшему.
    assert text.index("сигнал/шум") < text.index("коэффициент вариации")


def test_at_most_three_metrics_are_named():
    """Список для оператора, а не дамп всех восьми показателей."""
    verdict = quality_verdict("POOR", {
        "snr": 0.01, "cnr": 0.02, "efc": 0.03,
        "fber": 0.04, "gradient_sharpness": 0.05,
    })

    assert verdict["recommendation"].count(",") <= 2


def test_poor_without_a_single_failing_metric_still_asks_for_a_repeat():
    """Балл складывается из весов: он может упасть ниже порога и без нулей."""
    verdict = quality_verdict("POOR", {"snr": 0.6, "cnr": 0.55})

    assert verdict["suitable"] is False
    assert "повторное исследование" in verdict["recommendation"]
    assert "Наихудшие показатели" not in verdict["recommendation"]


def test_an_unknown_category_is_not_called_suitable():
    """Непонятная категория — это не «пригодно»: так решать не автоматике."""
    verdict = quality_verdict("", {})

    assert verdict["suitable"] is False
