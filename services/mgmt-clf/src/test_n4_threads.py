"""Перехват ограничения потоков, которое ставит вендоренный N4."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from n4_threads import N4_THREADS, itk_threads

sitk = pytest.importorskip("SimpleITK")


def test_n4_gets_more_threads_than_the_vendored_code_asks_for():
    """Авторский код ставит два потока первой строкой `n4_masked`, на каждый
    вызов. Выставить значение снаружи поэтому нельзя — оно будет перетёрто."""
    original = sitk.ProcessObject.SetGlobalDefaultNumberOfThreads
    before = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()

    with itk_threads(7) as threads:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)  # ровно как в vendor
        assert sitk.ProcessObject.GetGlobalDefaultNumberOfThreads() == 7
        assert threads == 7

    assert sitk.ProcessObject.SetGlobalDefaultNumberOfThreads is original
    assert sitk.ProcessObject.GetGlobalDefaultNumberOfThreads() == before


def test_the_interception_is_undone_when_preparation_fails():
    """Иначе одна неудачная сессия оставила бы подменённый SimpleITK навсегда."""
    original = sitk.ProcessObject.SetGlobalDefaultNumberOfThreads

    with pytest.raises(ValueError):
        with itk_threads(7):
            raise ValueError("preprocessing blew up")

    assert sitk.ProcessObject.SetGlobalDefaultNumberOfThreads is original


def test_the_default_leaves_cores_for_the_rest_of_the_machine():
    """Сервис делит машину с сегментацией и с людьми; все ядра не наши."""
    assert 1 <= N4_THREADS <= 8


def test_the_environment_can_override_the_default(monkeypatch):
    monkeypatch.setenv("MGMT_N4_THREADS", "3")
    import importlib

    import n4_threads
    assert importlib.reload(n4_threads).N4_THREADS == 3
    monkeypatch.delenv("MGMT_N4_THREADS")
    importlib.reload(n4_threads)
