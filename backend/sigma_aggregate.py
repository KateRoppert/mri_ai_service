"""Подсчёт сводных чисел по журналу событий СИГМЫ.

Один модуль на обе стороны: по нему считает и сводная панель, и документ
свода, который уходит на платформу. Это не борьба с дублированием ради
красоты. Панель и документ показывают одно и то же разным зрителям, и если
они разойдутся — панель скажет 84 исследования, а документ 81, — объяснить
расхождение будет нечем, а доверие к обоим числам пропадёт. Общая функция
делает совпадение свойством конструкции, а не удачи.

Считается по журналу `sigma_events`, то есть по тому, что реально уехало в
СИГМУ, а не по отчётам сегментации заново. Организация вообще есть только
здесь: отчёты её не знают.

Модуль не ходит в базу и ничего не знает о ней: на вход идут строки, на
выход — числа. Поэтому он одинаково работает в контейнере сервиса и в
контейнере панели, куда его копирует сборка.
"""
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

#: Модальность -> классы, которые в ней вообще возможны. Разделение не
#: косметическое: `modality` в документе свода — одно скалярное поле, и
#: суммировать МРТ с рентгеном в одном `studies_total` значит складывать
#: несравнимое.
CLASSES_BY_MODALITY: Dict[str, Tuple[str, ...]] = {
    "Mri": ("normal", "glioblastoma", "multiple_sclerosis"),
    "Cr": ("normal", "tuberculosis"),
}

#: `description` события -> ключ класса в своде. Расходятся они только в
#: рассеянном склерозе: в событии он с пробелом, в своде с подчёркиванием.
CLASS_BY_DESCRIPTION = {
    "normal": "normal",
    "glioblastoma": "glioblastoma",
    "multiple sclerosis": "multiple_sclerosis",
    "tuberculosis": "tuberculosis",
}

NORMAL = "normal"

UNKNOWN_SOURCE = "организация не указана"

DEFAULT_MODALITY = "Mri"


def class_of(description) -> str:
    """Ключ класса по описанию события.

    Незнакомое описание возвращается как есть, а не отбрасывается: новый тип
    поражения появится в данных раньше, чем в этом словаре, и потерять его
    из отчётности хуже, чем показать непривычным словом.
    """
    text = str(description or "").strip()
    return CLASS_BY_DESCRIPTION.get(text, text)


def modality_of(value) -> str:
    return str(value or "").strip() or DEFAULT_MODALITY


def source_of(value) -> str:
    return str(value or "").strip() or UNKNOWN_SOURCE


def by_modality(rows: Iterable[dict]) -> Dict[str, dict]:
    """Сводные числа по каждой модальности, встреченной в событиях.

    Модальность без единого события в выдачу не попадает. Пустой документ —
    это утверждение «за период рентгенов не было»; если рентгены просто не
    настроены, утверждение ложное, и отправлять его нельзя.
    """
    classes: Dict[str, Counter] = {}
    organizations: Dict[str, Dict[str, Counter]] = {}

    for row in rows:
        modality = modality_of(row.get("modality"))
        name = class_of(row.get("description"))
        organization = source_of(row.get("source"))
        classes.setdefault(modality, Counter())[name] += 1
        organizations.setdefault(modality, {}).setdefault(
            organization, Counter())[name] += 1

    result: Dict[str, dict] = {}
    for modality, counts in classes.items():
        total = sum(counts.values())
        # Нули по классам, возможным в этой модальности, проставляются явно:
        # отсутствие ключа платформа прочтёт как «не измеряли», а ноль — как
        # «измеряли, не нашли». Это разные утверждения.
        by_class = {key: 0 for key in CLASSES_BY_MODALITY.get(modality, ())}
        by_class.update(counts)
        result[modality] = {
            "studies_total": total,
            "detected_total": total - by_class.get(NORMAL, 0),
            "by_class": by_class,
            "by_organization": {
                name: dict(counter)
                for name, counter in sorted(organizations[modality].items())
            },
        }
    return result


def totals(rows: Sequence[dict]) -> dict:
    """Сводка по всем модальностям сразу — для панели.

    Панель показывает работу сервиса целиком, одним табло, поэтому здесь
    модальности складываются. В документ свода такая сумма не идёт.
    """
    classes: Counter = Counter()
    organizations: Dict[str, Counter] = {}
    for row in rows:
        name = class_of(row.get("description"))
        classes[name] += 1
        organizations.setdefault(source_of(row.get("source")),
                                 Counter())[name] += 1
    total = sum(classes.values())
    return {
        "studies_total": total,
        "detected_total": total - classes.get(NORMAL, 0),
        "normal_share": (classes.get(NORMAL, 0) / total) if total else None,
        "by_class": dict(classes),
        "by_organization": {name: dict(counter)
                            for name, counter in sorted(organizations.items())},
    }


def known_classes() -> List[str]:
    """Все классы, какие бывают, в устойчивом порядке — для схем и панели."""
    seen: List[str] = []
    for modality in ("Mri", "Cr"):
        for name in CLASSES_BY_MODALITY[modality]:
            if name not in seen:
                seen.append(name)
    return seen
