"""
Насколько попарный диф и сквозные треки расходятся в вердиктах.

Два метода динамики РС живут рядом и считают по-разному:

    lesion_diff   — дилатация по Чебышёву, один-ко-многим, порог роста «ИЛИ»,
                    статусы new / growing / stable / resolved
    lesion_tracks — венгерское сопоставление по расстояниям в миллиметрах,
                    один-к-одному, порог роста «И», события
                    new / growing / shrinking / stable / disappeared

Расхождение ОЖИДАЕМО практически у каждого пациента, а не в пограничных
случаях: счёта меняются вместе с допуском в 11 парах сессий из 11
(`research/ms_diff_tolerance/`). Поэтому оно не прячется, а показывается
врачу — см. `comparison_mode` в `configs/ms_tracking_config.yaml`.

ПОЧЕМУ ТАБЛИЦА ЗАДАНА ЯВНО, А НЕ ВЫЧИСЛЯЕТСЯ. Ошибка в разбиении на
«противоречие» и «новую категорию» не падает: она тихо даёт счётчик, который
врач принимает за измерение. Поэтому каждая пара статусов перечислена, и у
каждой записано, почему она отнесена именно туда.

Общий ключ сравнения — номер метки из карты Этапа 08
(`*_segmask_labels.nii.gz`): оба метода читают одну и ту же карту, компоненты
заново не выделяются (см. `lesion_tracks`).
"""

import logging
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

#: Статусы старого метода, означающие, что очаг есть в текущей сессии.
_OLD_PRESENT = ("new", "growing", "stable")

#: Статус старого метода, означающий, что очага в текущей сессии нет.
_OLD_ABSENT = "resolved"

#: События трекинга, означающие, что очаг есть в текущей сессии.
_NEW_PRESENT = ("new", "growing", "shrinking", "stable")

#: Событие трекинга, означающее, что очаг исчез в текущей сессии.
_NEW_ABSENT = "disappeared"

#: Пары (статус старого, событие нового), означающие ОДНО И ТО ЖЕ.
_AGREEMENT = {
    ("new", "new"),
    ("growing", "growing"),
    ("stable", "stable"),
    # Разные слова, один смысл: очаг был и его не стало.
    ("resolved", "disappeared"),
}

#: Пары, где новый метод УТОЧНЯЕТ старый, а не противоречит ему.
#:
#: Единственный случай — регресс. Старый метод категории «уменьшается» не
#: имеет вовсе и по построению сваливает её в «стабилен»; новый различает.
#: Если считать это противоречием, счётчик расхождений будет состоять в
#: основном из регрессов и перестанет что-либо значить — а регресс на терапию
#: это ровно то, ради чего вкладка и добавлялась.
_NEW_CATEGORY = {
    ("stable", "shrinking"),
}


def compare_verdicts(
    diff_pair: Dict,
    tracks: Dict,
    from_session_id: str,
    to_session_id: str,
) -> Dict:
    """Расхождение вердиктов по одной паре соседних сессий.

    Args:
        diff_pair: ответ `lesion_diff.compare_labeled_masks` по этой паре.
        tracks: ответ `lesion_tracks.build_tracks` по всей истории пациента;
            точки вне этой пары игнорируются.
        from_session_id: более ранняя сессия пары.
        to_session_id: более поздняя.

    Returns:
        {"conflicts": [...], "new_categories": [...],
         "conflict_count": int, "new_category_count": int},
        где запись — {"component_id", "track_id", "old_status", "new_event"};
        `None` в статусе или событии означает, что этот метод об очаге
        промолчал, `None` в `track_id` — что очаг виден только старому методу.

        СЧЁТА СЧИТАЮТ ОЧАГИ, А НЕ ЗАПИСИ. Один спорный очаг даёт две записи,
        когда старый метод назвал прежний очаг исчезнувшим, а текущий — новым,
        тогда как новый метод их сопоставил: это одно разногласие об одном
        очаге, выраженное в двух пространствах ключей. Счётчик показывается
        рядом со вкладкой, где строка — это очаг, поэтому считать надо в тех же
        единицах, иначе число завышено на каждом таком случае. Сами записи
        сохранены поимённо: замеру в `research/` они нужны целиком.
    """
    old_present, old_absent = _old_verdicts(diff_pair)
    new_present, new_absent = _new_verdicts(tracks, from_session_id, to_session_id)
    # К какому треку новый метод относит очаг ПРЕЖНЕЙ сессии. Нужно, чтобы
    # привязать к очагу запись «старый метод счёл его исчезнувшим»: сам новый
    # метод её не выдаёт — он этот очаг сопоставил, — но знает, частью какого
    # трека тот стал. Без этой привязки одно разногласие об одном очаге
    # считалось бы дважды.
    track_by_previous = _tracks_by_component(tracks, from_session_id)

    conflicts: List[Dict] = []
    new_categories: List[Dict] = []

    # ДВА РАЗДЕЛЬНЫХ ПРОСТРАНСТВА КЛЮЧЕЙ, и смешивать их нельзя.
    #
    # Номер метки уникален внутри сессии, но НЕ между сессиями: очаг №5
    # текущей сессии и очаг №5 прежней — разные очаги. Присутствующие
    # сверяются по метке текущей сессии, исчезнувшие — по метке прежней.
    # Сравнив их в одном словаре, мы получили бы расхождение там, где методы
    # говорят о разных вещах.
    for namespace, namespace_old, namespace_new in (
        ("present", old_present, new_present),
        ("absent", old_absent, new_absent),
    ):
        for component_id in sorted(set(namespace_old) | set(namespace_new)):
            old_status = namespace_old.get(component_id)
            track_id, new_event = namespace_new.get(component_id, (None, None))
            if track_id is None and namespace == "absent":
                track_id = track_by_previous.get(component_id)
            entry = {"component_id": component_id,
                     "track_id": track_id,
                     "old_status": old_status,
                     "new_event": new_event}

            if (old_status, new_event) in _AGREEMENT:
                continue
            if (old_status, new_event) in _NEW_CATEGORY:
                new_categories.append(entry)
                continue
            # Сюда попадает и односторонняя запись (один из методов
            # промолчал). Это тоже расхождение, и ожидаемо частое: старый
            # метод позволяет текущему очагу поглотить несколько прежних, и
            # лишние не попадают в resolved вообще (KI-074).
            entry["_key"] = _lesion_key(entry, namespace)
            conflicts.append(entry)

    for entry in new_categories:
        entry["_key"] = _lesion_key(entry, "present")

    return {
        "conflicts": [{k: v for k, v in e.items() if k != "_key"}
                      for e in conflicts],
        "new_categories": [{k: v for k, v in e.items() if k != "_key"}
                           for e in new_categories],
        "conflict_count": len({e["_key"] for e in conflicts}),
        "new_category_count": len({e["_key"] for e in new_categories}),
    }


def _tracks_by_component(tracks: Dict, session_id: str) -> Dict[int, str]:
    """Метка очага в данной сессии → трек, которому новый метод её отдал."""
    mapping: Dict[int, str] = {}
    for track in tracks.get("tracks") or []:
        for point in track.get("points") or []:
            if point.get("session_id") == session_id and point.get("component_id") is not None:
                mapping[int(point["component_id"])] = track.get("track_id")
    return mapping


def _lesion_key(entry: Dict, namespace: str):
    """Единица счёта — очаг.

    Трек нового метода и есть очаг во вкладке: по нему две записи об одном
    разногласии (прежняя метка «исчезла», текущая «новая») схлопываются в одну.
    Очаг, которого новый метод не видит, трека не имеет, и тогда ключом
    остаётся его метка вместе с пространством: номера в разных сессиях
    независимы.
    """
    if entry["track_id"] is not None:
        return ("track", entry["track_id"])
    return ("old", namespace, entry["component_id"])


def _old_verdicts(diff_pair: Dict) -> tuple:
    """Вердикты попарного дифа, разложенные по двум пространствам ключей."""
    present: Dict[int, str] = {}
    absent: Dict[int, str] = {}

    for lesion in diff_pair.get("lesions") or []:
        status = lesion.get("status")
        label = lesion.get("label")
        if label is None:
            continue
        if status in _OLD_PRESENT:
            present[int(label)] = status
        elif status == _OLD_ABSENT:
            absent[int(label)] = status
        else:
            logger.warning("Неизвестный статус попарного дифа: %r", status)

    return present, absent


def _new_verdicts(tracks: Dict, from_session_id: str, to_session_id: str) -> tuple:
    """Вердикты трекинга по этой паре, в тех же двух пространствах.

    Значение — (track_id, событие): идентификатор трека нужен, чтобы схлопнуть
    два разногласия об одном очаге в одно (см. `_lesion_key`).

    Событие в точке `to_session_id` посчитано относительно предыдущей точки
    трека, то есть `from_session_id` — пары всегда соседние, как и у дифа.
    """
    present: Dict[int, tuple] = {}
    absent: Dict[int, tuple] = {}

    for track in tracks.get("tracks") or []:
        track_id = track.get("track_id")
        points = {p["session_id"]: p for p in track.get("points") or []}
        point = points.get(to_session_id)
        if point is None:
            continue

        event = point.get("event")
        if event in _NEW_PRESENT and point.get("component_id") is not None:
            present[int(point["component_id"])] = (track_id, event)
        elif event == _NEW_ABSENT:
            # Метки в текущей сессии нет — ключ берётся из прежней.
            previous = points.get(from_session_id)
            if previous and previous.get("component_id") is not None:
                absent[int(previous["component_id"])] = (track_id, event)

    return present, absent
