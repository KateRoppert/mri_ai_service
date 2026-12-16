"""Схлопывание лобарного атласа до долей и контур.

Просмотрщик грузил сырой атлас Harvard-Oxford — 48 корковых областей в
палитре freesurfer, — а таблица отчёта показывает 6 долей своими цветами.
Сопоставить картинку с таблицей было нельзя ни при какой прозрачности: у
них разная легенда.

Источник правды один — `data/templates/lobar_atlas/lobar_mapping.json`, тот
же файл, по которому считается отчёт. Номера, названия и цвета берутся
оттуда и во фронтенде не дублируются.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from lobar_overlay import (OUTSIDE_ATLAS_INDEX, collapse_to_lobes,
                           load_lobe_mapping, outline)

REAL_MAPPING = (Path(__file__).resolve().parents[1] / "data" / "templates"
                / "lobar_atlas" / "lobar_mapping.json")


def _mapping_file(tmp_path: Path, lobes, regions) -> Path:
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"atlas_name": "t", "lobes": lobes,
                                "regions": regions}), encoding="utf-8")
    return path


# ------------------------------------------------- соответствие и палитра

def test_lobe_numbers_follow_the_mapping_file_order():
    """Порядок задаёт файл, а не код: добавление доли не переставит прежние."""
    mapping = load_lobe_mapping(REAL_MAPPING)

    assert mapping["order"][:3] == ["frontal", "temporal", "parietal"]
    assert mapping["palette"][0]["index"] == 1
    assert mapping["palette"][0]["key"] == "frontal"


def test_every_region_of_the_atlas_maps_to_a_lobe():
    """48 регионов Harvard-Oxford обязаны быть разобраны все."""
    mapping = load_lobe_mapping(REAL_MAPPING)

    assert len(mapping["region_to_lobe"]) == 48
    assert set(mapping["region_to_lobe"]) == set(range(1, 49))


def test_the_palette_carries_the_colours_of_the_report():
    """Цвет берётся из того же файла, что и таблица отчёта."""
    raw = json.loads(REAL_MAPPING.read_text(encoding="utf-8"))
    mapping = load_lobe_mapping(REAL_MAPPING)

    for entry in mapping["palette"]:
        assert entry["color"] == raw["lobes"][entry["key"]]["color"]
        assert entry["name_ru"] == raw["lobes"][entry["key"]]["name_ru"]


def test_the_reserved_index_is_not_a_lobe():
    """7 отдан под «вне зон атласа» во втором режиме."""
    mapping = load_lobe_mapping(REAL_MAPPING)

    assert OUTSIDE_ATLAS_INDEX not in {e["index"] for e in mapping["palette"]}


# --------------------------------------------------------- схлопывание

def test_regions_of_one_lobe_become_one_label(tmp_path):
    path = _mapping_file(
        tmp_path,
        {"frontal": {"name_ru": "Лобная", "color": "#f00"},
         "temporal": {"name_ru": "Височная", "color": "#0f0"}},
        {"1": {"lobe": "frontal"}, "2": {"lobe": "frontal"},
         "3": {"lobe": "temporal"}})
    mapping = load_lobe_mapping(path)
    atlas = np.array([[1, 2, 3, 0]], dtype=np.int16)

    assert collapse_to_lobes(atlas, mapping["region_to_lobe"]).tolist() == [[1, 1, 2, 0]]


def test_an_unknown_region_label_becomes_background(tmp_path):
    """Review Focus 2: атлас и файл соответствия могут разойтись.

    Падать на этом нельзя — врач получил бы пустой просмотрщик вместо
    картинки с одной отсутствующей областью.
    """
    path = _mapping_file(tmp_path, {"frontal": {"name_ru": "Л", "color": "#f00"}},
                         {"1": {"lobe": "frontal"}})
    mapping = load_lobe_mapping(path)

    result = collapse_to_lobes(np.array([[1, 99]], dtype=np.int16),
                               mapping["region_to_lobe"])

    assert result.tolist() == [[1, 0]]


# -------------------------------------------------------------- контур

def test_the_outline_keeps_only_boundary_voxels():
    """Сплошной блок становится оболочкой: внутренность обнуляется."""
    labels = np.zeros((7, 7, 7), dtype=np.int16)
    labels[1:6, 1:6, 1:6] = 1

    shell = outline(labels)

    assert shell[3, 3, 3] == 0          # центр пуст
    assert shell[1, 3, 3] == 1          # стенка цела
    assert int((shell > 0).sum()) < int((labels > 0).sum())


def test_the_outline_separates_adjacent_lobes():
    """Граница между долями обязана остаться видимой с обеих сторон."""
    labels = np.zeros((1, 1, 6), dtype=np.int16)
    labels[0, 0, :3] = 1
    labels[0, 0, 3:] = 2

    shell = outline(labels)

    assert shell[0, 0, 2] == 1 and shell[0, 0, 3] == 2


def test_a_single_voxel_lobe_survives_the_outline():
    """Мелкая область вся является границей и исчезнуть не должна."""
    labels = np.zeros((3, 3, 3), dtype=np.int16)
    labels[1, 1, 1] = 4

    assert outline(labels)[1, 1, 1] == 4


def test_the_outline_leaves_the_background_alone():
    labels = np.zeros((4, 4, 4), dtype=np.int16)

    assert not outline(labels).any()


def test_the_outline_is_one_voxel_thick():
    """Толще — и контур снова начнёт закрывать поражение."""
    labels = np.zeros((9, 9, 9), dtype=np.int16)
    labels[1:8, 1:8, 1:8] = 1

    shell = outline(labels)

    # Вдоль центральной линии: стенка, пусто внутри, стенка.
    line = shell[1:8, 4, 4].tolist()
    assert line == [1, 0, 0, 0, 0, 0, 1]


# ------------------------------- цвета долей против палитры поражения

#: Палитра маски во фронтенде (`createSegmentationColormap`, `createMsColormap`):
#: зелёный некроз, жёлтый отёк, красная усиливающаяся опухоль. Здесь она
#: продублирована осознанно — это контракт между просмотрщиком и атласом, и
#: нарушить его можно только правкой одного из двух файлов.
LESION_PALETTE = ("#00ff00", "#ffff00", "#ff0000")

#: Порог различимости в OKLab ΔE ×100. Ниже — «трудно различить даже с полным
#: цветовосприятием» по шкале валидатора категориальных палитр.
MIN_DELTA_E = 15.0


def _oklab(hex_color: str):
    """sRGB → OKLab. Формула Björn Ottosson, та же, что в валидаторе палитр."""
    import math

    def to_linear(channel: float) -> float:
        return (channel / 12.92 if channel <= 0.04045
                else ((channel + 0.055) / 1.055) ** 2.4)

    r, g, b = (to_linear(int(hex_color[i:i + 2], 16) / 255) for i in (1, 3, 5))
    l = math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s = math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _delta_e(first: str, second: str) -> float:
    a, b = _oklab(first), _oklab(second)
    return 100 * sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def test_the_delta_e_helper_agrees_with_the_validator():
    """Контроль самой меры: валидатор даёт 6.4 для этой пары."""
    assert _delta_e("#e74c3c", "#ff0000") == pytest.approx(6.4, abs=0.3)


@pytest.mark.parametrize("lesion_color", LESION_PALETTE)
def test_no_lobe_colour_collides_with_the_lesion_palette(lesion_color):
    """Доля и поражение не должны быть одного цвета.

    Так было с лобной долей: `#e74c3c` против красной усиливающейся опухоли
    `#ff0000` — ΔE 6.4 при нормальном зрении и 2.6 при дейтеранопии, то есть
    один и тот же красный. На снимке контуры долей сливались с ободком
    опухоли, и наложение было нечитаемым.
    """
    for entry in load_lobe_mapping(REAL_MAPPING)["palette"]:
        distance = _delta_e(entry["color"], lesion_color)
        assert distance >= MIN_DELTA_E, (
            f"{entry['key']} {entry['color']} против {lesion_color}: ΔE {distance:.1f}")
