"""Живое состояние расчёта MGMT по требованию.

Долговременный результат — это JSON рядом с маской. Здесь живёт только факт,
что расчёт идёт прямо сейчас, и он имеет смысл лишь пока жив процесс, который
его запустил: после перезапуска контейнера ничего не считается, и кнопка
обязана вернуться в исходное положение.
"""
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from mgmt_jobs import MgmtJobs


def settled(jobs, run_id, timeout=2.0):
    """Дождаться, пока у прогона не останется идущих задач."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        states = jobs.states(run_id)
        if not any(state.state == "running" for state in states.values()):
            return states
        time.sleep(0.01)
    raise AssertionError(f"задача не завершилась за {timeout} с")


@pytest.fixture
def jobs():
    return MgmtJobs()


def test_a_second_request_for_the_same_session_does_not_start_a_second_job(jobs):
    """Повторное нажатие не должно слать модель считать то же самое дважды."""
    release = threading.Event()
    calls = []

    def work():
        calls.append(1)
        release.wait(2)

    assert jobs.start("run", "sub-003", "ses-001", work) is True
    assert jobs.start("run", "sub-003", "ses-001", work) is False
    assert set(jobs.states("run")) == {"sub-003/ses-001"}
    assert jobs.states("run")["sub-003/ses-001"].state == "running"
    release.set()
    assert settled(jobs, "run") == {}
    assert calls == [1]


def test_a_finished_job_leaves_no_trace_because_the_report_is_on_disk(jobs):
    jobs.start("run", "sub-003", "ses-001", lambda: None)

    assert settled(jobs, "run") == {}


def test_a_failed_job_keeps_its_reason_for_the_doctor(jobs):
    """Причина обязана пережить задачу: в потоке её больше негде прочитать."""
    def work():
        raise ValueError("Missing atlas-space tumour segmentation")

    jobs.start("run", "sub-003", "ses-001", work)

    state = settled(jobs, "run")["sub-003/ses-001"]
    assert state.state == "failed"
    assert state.error == "Missing atlas-space tumour segmentation"


def test_a_failure_without_a_message_still_names_itself(jobs):
    """Пустое сообщение превратилось бы в «ошибка: » без объяснения."""
    jobs.start("run", "sub-003", "ses-001", lambda: (_ for _ in ()).throw(TimeoutError()))

    assert settled(jobs, "run")["sub-003/ses-001"].error == "TimeoutError"


def test_a_new_request_clears_the_previous_failure(jobs):
    """Повтор после ошибки не должен показывать старую причину рядом с работой."""
    jobs.start("run", "sub-003", "ses-001", lambda: (_ for _ in ()).throw(RuntimeError("service down")))
    settled(jobs, "run")

    release = threading.Event()
    assert jobs.start("run", "sub-003", "ses-001", lambda: release.wait(2)) is True
    assert jobs.states("run")["sub-003/ses-001"].state == "running"
    release.set()
    settled(jobs, "run")


def test_jobs_of_another_run_are_not_reported(jobs):
    jobs.start("other", "sub-003", "ses-001", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    settled(jobs, "other")

    assert jobs.states("run") == {}
    assert set(jobs.states("other")) == {"sub-003/ses-001"}


def test_two_sessions_of_one_run_are_tracked_apart(jobs):
    release = threading.Event()
    assert jobs.start("run", "sub-003", "ses-001", lambda: release.wait(2)) is True
    assert jobs.start("run", "sub-003", "ses-002", lambda: release.wait(2)) is True

    assert set(jobs.states("run")) == {"sub-003/ses-001", "sub-003/ses-002"}
    release.set()
    settled(jobs, "run")
