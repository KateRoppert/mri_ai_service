"""Идентификатор пациента в событии СИГМЫ.

Почему не `sub-XXX`, который писался раньше: он уникален только ВНУТРИ
датасета Kappa. Один человек в двух датасетах получает два номера, а два
разных человека из разных датасетов — один и тот же (KI-084, но наружу).
Муниципальная статистика на таком идентификаторе двоит людей и склеивает
разных.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from sigma_identity import IdentityError, event_id


def test_same_patient_gives_the_same_id():
    """Ради этого всё и делается: один человек — одна запись в статистике."""
    assert event_id("X116441", "s") == event_id("X116441", "s")


def test_different_patients_differ():
    assert event_id("X116441", "s") != event_id("P68571", "s")


def test_salt_changes_the_id():
    """Отсюда запрет менять соль: тот же человек станет двумя людьми."""
    assert event_id("X116441", "a") != event_id("X116441", "b")


def test_id_is_sixteen_hex_chars():
    value = event_id("X116441", "s")
    assert len(value) == 16
    assert all(char in "0123456789abcdef" for char in value)


def test_empty_salt_is_refused():
    """Без соли хеш короткого больничного номера перебирается за секунды,
    и деперсонализация становится фикцией."""
    with pytest.raises(IdentityError):
        event_id("X116441", "")


def test_whitespace_only_salt_is_refused():
    with pytest.raises(IdentityError):
        event_id("X116441", "   ")


def test_empty_patient_number_is_refused():
    with pytest.raises(IdentityError):
        event_id("", "s")


def test_surrounding_spaces_do_not_make_a_new_person():
    """Номер из тега DICOM приходит с пробелами по краям чаще, чем кажется."""
    assert event_id(" X116441 ", "s") == event_id("X116441", "s")
