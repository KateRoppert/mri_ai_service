"""Контракт вендоренного трекинга очагов и конфига под него.

Эти тесты сторожат ЧУЖОЙ код и наш конфиг к нему, а не нашу логику. Их работа
— упасть в день, когда вендоренный файл обновят из апстрима с другими
умолчаниями, а наш конфиг останется прежним: пороги роста и сопоставления
заданы в двух местах (там и в `configs/ms_tracking_config.yaml`), и разойтись
им нельзя молча.

Происхождение, коммит и правила обращения — `vendor/ms_lesion_tracking/PROVENANCE.md`.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from vendor.ms_lesion_tracking.lesion_tracking import (MatchConfig,
                                                      get_component_ids)

CONFIG_PATH = Path(__file__).parent.parent / "configs" / "ms_tracking_config.yaml"


def _config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_upstream_defaults_are_the_and_rule():
    """Порог роста у апстрима — «И», и мы его приняли осознанно.

    Наш собственный попарный диф считает по «ИЛИ» (rel 0.20 или abs 30 мм³) и
    обосновывает это в configs/ms_longitudinal_config.yaml. Здесь правило
    строго консервативнее: нужны оба условия сразу. Если апстрим когда-нибудь
    смягчит умолчания, этот тест обязан упасть — иначе вкладка траекторий
    поедет, а никто не заметит.
    """
    config = MatchConfig()

    assert config.relative_change_threshold == 0.25
    assert config.absolute_change_threshold_mm3 == 3.0


def test_upstream_candidate_thresholds_are_in_millimetres():
    """Кандидат на сопоставление: перекрытие ИЛИ центроид ≤ 3 мм ИЛИ поверхность ≤ 2 мм.

    Миллиметры здесь существенны: наш старый допуск задан в вокселях по
    Чебышёву, и расхождение между «тем, что решает» и «тем, что видно врачу»
    было отдельной ловушкой (KI-074).
    """
    config = MatchConfig()

    assert config.centroid_threshold_mm == 3.0
    assert config.surface_threshold_mm == 2.0


def test_component_ids_tolerate_gaps():
    """Фильтр по объёму обнуляет метки — номера остальных сдвигаться не должны.

    Номера очагов обязаны совпадать с картой Этапа 08: по ним к треку
    привязываются зоны McDonald и подсказка в просмотрщике.
    """
    component_map = np.array([[0, 1, 0, 3, 3]])

    assert get_component_ids(component_map) == [1, 3]


def test_tracking_config_pins_the_upstream_and_rule():
    """Секция match в конфиге обязана совпадать с умолчаниями апстрима.

    Конфиг существует, чтобы значения были видны и правились без залезания в
    чужой файл, а не чтобы тихо от него отъехать.
    """
    match = _config()["match"]
    upstream = MatchConfig()

    for field, value in match.items():
        assert value == getattr(upstream, field), (
            f"{field}: конфиг {value} против апстрима {getattr(upstream, field)}"
        )


def test_tracking_config_covers_every_upstream_threshold():
    """Ни один порог апстрима не должен остаться невидимым в конфиге."""
    expected = set(MatchConfig.__dataclass_fields__) - {"connectivity"}

    assert set(_config()["match"]) == expected


def test_connectivity_is_not_configurable():
    """Связность задавать нечем: компоненты берутся готовыми из Этапа 08.

    Ключ в конфиге создал бы впечатление, что его можно поменять, тогда как
    разбиение на очаги приходит из scripts/lesion_stats.py и меняется только
    там — вместе со всем остальным отчётом по РС.
    """
    assert "connectivity" not in _config()["match"]


def test_enable_and_comparison_are_separate_keys():
    """Два события — «откатиться к старому методу» и «закончить сравнение» —
    не должны тянуть друг друга."""
    config = _config()

    assert isinstance(config["enabled"], bool)
    assert isinstance(config["comparison_mode"], bool)


def test_min_lesion_volume_matches_the_rest_of_the_service():
    """Шумовой порог общий со scripts/lesion_stats.py и backend/lesion_diff.py.

    Разойдясь, он дал бы однопиксельный «очаг» в одной вкладке и его
    отсутствие в другой — расхождение без клинического смысла.
    """
    from lesion_diff import MIN_LESION_VOLUME_MM3

    assert _config()["min_lesion_volume_mm3"] == MIN_LESION_VOLUME_MM3


@pytest.mark.parametrize("name", ["lesion_tracking.py", "LICENSE", "PROVENANCE.md"])
def test_the_vendored_drop_is_complete(name):
    """Лицензия и происхождение обязаны ехать вместе с кодом."""
    assert (Path(__file__).parent / "vendor" / "ms_lesion_tracking" / name).is_file()
