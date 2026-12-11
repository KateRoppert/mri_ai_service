"""Тесты суточной отправки сводов в СИГМУ."""
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sigma_daily_stats import LOCAL, already_sent, local_day_bounds  # noqa: E402


def test_a_day_is_counted_in_local_time_not_utc():
    """День кончается в полночь по Новосибирску: отчётность читают люди."""
    start, end = local_day_bounds(date(2026, 12, 7))

    assert start == datetime(2026, 12, 6, 17, 0, tzinfo=timezone.utc)
    assert end == datetime(2026, 12, 7, 17, 0, tzinfo=timezone.utc)
    assert end - start == timedelta(days=1)


def test_day_bounds_are_half_open():
    """Конец суток совпадает с началом следующих и в них не входит."""
    _, first_end = local_day_bounds(date(2026, 12, 7))
    second_start, _ = local_day_bounds(date(2026, 12, 8))

    assert first_end == second_start


def test_local_zone_is_plus_seven():
    assert LOCAL.utcoffset(None) == timedelta(hours=7)


def test_no_trace_means_nothing_was_sent(tmp_path):
    assert already_sent(tmp_path / "нет.json") == set()


def test_a_joined_record_is_split_into_separate_periods(tmp_path):
    """За запуск уходит по документу на модальность, и след их склеивает.

    Сверять надо каждый: склеенная строка не совпадёт ни с одним
    идентификатором, и защита от повтора молча перестала бы работать.
    """
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({
        "contour": "emulator",
        "attempts": [
            {"correlation_id":
                "2026-12-07T00:00:00Z:2026-12-08T00:00:00Z:Mri, "
                "2026-12-07T00:00:00Z:2026-12-08T00:00:00Z:Cr",
             "sent": 2, "failed": 0},
        ],
    }), encoding="utf-8")

    assert already_sent(trace) == {
        "2026-12-07T00:00:00Z:2026-12-08T00:00:00Z:Mri",
        "2026-12-07T00:00:00Z:2026-12-08T00:00:00Z:Cr",
    }


@pytest.mark.parametrize("content", ["не json", "[]", "[1, 2]", ""])
def test_a_damaged_trace_does_not_stop_the_sending(tmp_path, content):
    """Испорченный след — повод отправить заново, а не упасть."""
    trace = tmp_path / "trace.json"
    trace.write_text(content, encoding="utf-8")

    assert already_sent(trace) == set()


def test_the_rolling_window_ends_on_a_day_boundary():
    """Иначе границы меняются каждую секунду и защита от повтора не сработает.

    Окно упирается в тот же конец суток, что и суточный документ, поэтому
    два запуска cron в один день дают один и тот же идентификатор периода.
    """
    from sigma_daily_stats import ROLLING_DAYS

    _, day_end = local_day_bounds(date(2026, 12, 7))
    rolling_start = day_end - timedelta(days=ROLLING_DAYS)

    assert day_end == datetime(2026, 12, 7, 17, 0, tzinfo=timezone.utc)
    assert rolling_start == datetime(2026, 11, 7, 17, 0, tzinfo=timezone.utc)
    # Граница не зависит от момента запуска: она выведена из даты суток.
    assert local_day_bounds(date(2026, 12, 7))[1] == day_end


def test_the_trace_shape_matches_the_other_sender(tmp_path):
    """Файл следа один на два скрипта: разные формы роняют соседа.

    Так уже случилось: суточный скрипт записал список, и отправка за
    произвольный период упала, прочитав его как объект.
    """
    import sigma_daily_stats
    import sigma_send_period_stats

    config = type("C", (), {"contour": "emulator", "endpoint": "http://x"})()
    result = type("R", (), {"sent": 1, "failed": 0, "attempts": []})()
    trace = tmp_path / "trace.json"

    sigma_daily_stats._append_trace(trace, config, "период:Mri", result)
    # Второй скрипт должен дописать свою попытку в тот же файл без падения.
    sigma_send_period_stats._append_trace(trace, config, "период:Cr", result)

    written = json.loads(trace.read_text(encoding="utf-8"))
    assert [a["correlation_id"] for a in written["attempts"]] == [
        "период:Mri", "период:Cr",
    ]
