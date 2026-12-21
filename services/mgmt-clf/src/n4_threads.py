"""Сколько потоков отдать коррекции поля N4 в вендоренном препроцессинге.

Адаптация снаружи вендоренного кода, по правилу из `vendor/PROVENANCE.md`:
сам файл не правится, вся подгонка живёт рядом.

Почему понадобилось. N4 — это 102 из 103.8 с расчёта на сессию (замер в
KI-089), а `vendor/preprocessing.n4_masked` первой строкой вызывает
`sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)` и делает это на каждый
вызов. Выставить значение снаружи поэтому нельзя — оно будет перетёрто.
Единственный способ, не трогая вендоренный файл, — перехватить сам вызов.

Почему это допустимо. Замер 18.12.2026 на sub-240: 2 потока — 32.8 с на
модальность, 8 — 9.5 с, 16 — 6.5 с. Результат при этом не побитово
одинаков: максимальное расхождение около 1e-5 от размаха яркостей, то есть
порядок суммирования в параллельной редукции, а не другой расчёт.

Число потоков поэтому едет в отчёт как часть происхождения, а не как
настройка производительности: если эталонный случай от автора когда-нибудь
приедет и числа разойдутся в последнем разряде, причина будет известна.
"""
import os
from contextlib import contextmanager

#: Умолчание — не все ядра: сервис делит машину с сегментацией и с людьми.
#: Восемь дают ускорение примерно втрое, шестнадцать — вчетверо с небольшим.
N4_THREADS = max(1, int(os.environ.get("MGMT_N4_THREADS") or min(8, os.cpu_count() or 1)))


@contextmanager
def itk_threads(count: int = None):
    """Выполнить блок так, будто вендоренный код просит `count` потоков.

    Перехватывается именно сеттер, а не значение: вендоренный код ставит своё
    число внутри, и любое выставленное заранее значение он перетрёт.
    """
    import SimpleITK as sitk

    threads = N4_THREADS if count is None else count
    original = sitk.ProcessObject.SetGlobalDefaultNumberOfThreads
    previous = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads = lambda _requested: original(threads)
    try:
        original(threads)
        yield threads
    finally:
        # Восстановить обязательно: иначе одна неудачная сессия оставила бы
        # подменённый SimpleITK на весь срок жизни процесса.
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads = original
        original(previous)
