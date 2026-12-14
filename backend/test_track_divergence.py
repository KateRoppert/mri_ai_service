"""Подсчёт расхождения между попарным дифом и сквозными треками.

Тесты здесь работают на готовых структурах, без файлов: сравнение — чистая
функция от двух вердиктов.

Почему таблица соответствия проверяется так подробно: ошибка в ней НЕ ПАДАЕТ.
Она тихо даёт счётчик расхождений, который врач принимает за измерение. Это
хуже отсутствия счётчика, поэтому каждая клетка таблицы прибита тестом.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from track_divergence import compare_verdicts


def _diff(*lesions) -> dict:
    """Ответ compare_labeled_masks: статус на очаг."""
    return {"lesions": [{"label": label, "status": status}
                        for label, status in lesions]}


def _tracks(*specs) -> dict:
    """Ответ build_tracks. spec = (track_id, [(session, component_id, event)])."""
    return {
        "sessions": ["ses-001", "ses-002"],
        "tracks": [
            {"track_id": track_id,
             "points": [{"session_id": s, "component_id": c, "event": e,
                         "volume_mm3": None if c is None else 100.0}
                        for s, c, e in points],
             "needs_visual_check": False, "overall_trend": "stable"}
            for track_id, points in specs
        ],
    }


def _compare(diff, tracks):
    return compare_verdicts(diff, tracks, "ses-001", "ses-002")


# ------------------------------------------------------------- согласие

def test_identical_verdicts_produce_no_entries():
    result = _compare(
        _diff((1, "stable")),
        _tracks(("T1", [("ses-001", 1, "new"), ("ses-002", 1, "stable")])),
    )

    assert result["conflict_count"] == 0
    assert result["new_category_count"] == 0


def test_resolved_and_disappeared_mean_the_same_thing():
    """Разные слова у двух методов, один смысл — не расхождение."""
    result = _compare(
        _diff((4, "resolved")),
        _tracks(("T1", [("ses-001", 4, "new"), ("ses-002", None, "disappeared")])),
    )

    assert result["conflict_count"] == 0


# ----------------------------------------------------------- ключи и зоны

def test_present_lesions_are_keyed_by_the_current_session_label():
    """Общий ключ — метка Этапа 08: оба метода читают одну карту."""
    result = _compare(
        _diff((7, "growing")),
        _tracks(("T1", [("ses-001", 7, "new"), ("ses-002", 7, "stable")])),
    )

    assert [c["component_id"] for c in result["conflicts"]] == [7]


def test_absent_lesions_are_keyed_by_the_previous_session_label():
    """У исчезнувшего очага метки в текущей сессии нет — ключ берётся из прежней.

    Здесь методы считают исчезнувшими РАЗНЫЕ очаги: старый — девятый, новый —
    третий. Обе записи должны попасть в расхождения со своими номерами; если
    бы ключ брался из текущей сессии, очаг 3 не нашёлся бы вовсе.
    """
    result = _compare(
        _diff((9, "resolved")),
        _tracks(("T1", [("ses-001", 3, "new"), ("ses-002", None, "disappeared")])),
    )

    assert {c["component_id"] for c in result["conflicts"]} == {9, 3}


def test_the_present_and_absent_namespaces_do_not_leak():
    """Номер метки уникален внутри сессии, НЕ между сессиями.

    Очаг №5 в текущей сессии и очаг №5 в прежней — разные очаги. Сравнив их
    как один, счётчик показал бы расхождение там, где методы вообще говорят о
    разных вещах. Поэтому присутствующие и исчезнувшие сверяются раздельно.
    """
    result = _compare(
        # Очаг 5 появился в текущей сессии; очаг 5 прежней сессии исчез.
        _diff((5, "new"), (5, "resolved")),
        _tracks(
            ("T1", [("ses-002", 5, "new")]),
            ("T2", [("ses-001", 5, "new"), ("ses-002", None, "disappeared")]),
        ),
    )

    assert result["conflict_count"] == 0


# -------------------------------------------------------- новая категория

def test_shrinking_against_stable_is_a_new_category_not_a_conflict():
    """У старого метода категории «уменьшается» нет вовсе: он сваливает регресс
    в «стабилен» по построению. Новый его различает — это уточнение, а не
    противоречие.

    Смешав это с противоречиями, счётчик состоял бы в основном из регрессов и
    перестал бы что-либо значить.
    """
    result = _compare(
        _diff((2, "stable")),
        _tracks(("T1", [("ses-001", 2, "new"), ("ses-002", 2, "shrinking")])),
    )

    assert result["conflict_count"] == 0
    assert result["new_category_count"] == 1
    entry = result["new_categories"][0]
    assert (entry["component_id"], entry["old_status"], entry["new_event"]) == (
        2, "stable", "shrinking")


# ------------------------------------------------------------ противоречия

def test_growing_against_stable_is_a_conflict():
    """Порог роста «ИЛИ» против «И» — ожидаемый и настоящий конфликт."""
    result = _compare(
        _diff((3, "growing")),
        _tracks(("T1", [("ses-001", 3, "new"), ("ses-002", 3, "stable")])),
    )

    assert result["conflict_count"] == 1
    entry = result["conflicts"][0]
    assert (entry["component_id"], entry["old_status"], entry["new_event"]) == (
        3, "growing", "stable")


def test_opposite_directions_are_a_conflict():
    """«Растёт» против «уменьшается» — не уточнение, а прямое противоречие."""
    result = _compare(
        _diff((6, "growing")),
        _tracks(("T1", [("ses-001", 6, "new"), ("ses-002", 6, "shrinking")])),
    )

    assert result["conflict_count"] == 1
    assert result["new_category_count"] == 0


def test_a_lesion_the_old_method_swallowed_is_a_conflict():
    """Систематическое расхождение, предсказанное заранее (KI-074).

    Старый метод позволяет текущему очагу поглотить несколько прежних: лишний
    прежний очаг не попадает в resolved вообще. Венгерское сопоставление
    называет его исчезнувшим. Односторонняя запись — тоже расхождение.
    """
    result = _compare(
        _diff((1, "stable")),  # про очаг 2 прежней сессии старый метод молчит
        _tracks(
            ("T1", [("ses-001", 1, "new"), ("ses-002", 1, "stable")]),
            ("T2", [("ses-001", 2, "new"), ("ses-002", None, "disappeared")]),
        ),
    )

    assert result["conflict_count"] == 1
    entry = result["conflicts"][0]
    assert (entry["component_id"], entry["old_status"], entry["new_event"]) == (
        2, None, "disappeared")
    assert entry["track_id"] == "T2"


def test_one_lesion_split_by_the_old_method_counts_once():
    """Старый метод назвал прежний очаг исчезнувшим, а текущий — новым;
    новый метод их сопоставил. Это ОДИН спорный очаг, а не два.

    Счётчик показывается рядом со вкладкой, где строка — это очаг. Считая в
    других единицах, чем отображаешь, получаешь число, которое врач примет за
    измерение, а оно завышено вдвое на каждом таком случае.
    """
    result = _compare(
        _diff((8, "resolved"), (8, "new")),
        _tracks(("T1", [("ses-001", 8, "new"), ("ses-002", 8, "stable")])),
    )

    assert result["conflict_count"] == 1
    # Обе записи сохранены: замеру в research они нужны поимённо.
    assert len(result["conflicts"]) == 2
    assert {c["track_id"] for c in result["conflicts"]} == {"T1"}


def test_a_lesion_only_the_new_method_sees_as_new_is_a_conflict():
    """Присутствующий очаг, о котором старый метод ничего не сказал."""
    result = _compare(
        _diff(),
        _tracks(("T1", [("ses-002", 11, "new")])),
    )

    assert result["conflict_count"] == 1
    assert result["conflicts"][0]["old_status"] is None


# ------------------------------------------------------------- устойчивость

def test_sessions_outside_the_pair_are_ignored():
    """У трека есть точки и в других сессиях; сверяется только эта пара."""
    tracks = {
        "sessions": ["ses-001", "ses-002", "ses-003"],
        "tracks": [{
            "track_id": "T1",
            "points": [
                {"session_id": "ses-001", "component_id": 1, "event": "new",
                 "volume_mm3": 100.0},
                {"session_id": "ses-002", "component_id": 1, "event": "stable",
                 "volume_mm3": 100.0},
                {"session_id": "ses-003", "component_id": 1, "event": "growing",
                 "volume_mm3": 300.0},
            ],
            "needs_visual_check": False, "overall_trend": "growing",
        }],
    }

    assert compare_verdicts(_diff((1, "stable")), tracks,
                            "ses-001", "ses-002")["conflict_count"] == 0


def test_an_unreliable_pair_without_lesions_is_not_a_divergence():
    """Пустая пара с обеих сторон — нечего сравнивать, а не «всё разошлось»."""
    result = _compare(_diff(), {"sessions": ["ses-001", "ses-002"], "tracks": []})

    assert result["conflicts"] == [] and result["new_categories"] == []
    assert result["conflict_count"] == 0 and result["new_category_count"] == 0
