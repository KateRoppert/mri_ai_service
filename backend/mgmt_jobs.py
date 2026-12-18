"""Live state of on-demand MGMT inference, held in this process only.

The durable result is the `*_mgmt_report.json` next to the mask; what lives
here is the fact that a job is in flight. That fact only matters while the
process that started it is alive, so a container restart clears it and the
button returns to its initial state — which is correct, because nothing is
computing any more.

Inference runs in a thread rather than a subprocess: the work is a wait on the
inference service, not CPU in this process, and a thread keeps the exception
where we can read it. A thread's traceback reaches no request on its own,
which is why every reason is captured into the registry below.
"""
import logging
import threading
from typing import Callable, Dict, Tuple

from models import MgmtJobState

logger = logging.getLogger(__name__)

JobKey = Tuple[str, str, str]


def session_key(patient_id: str, session_id: str) -> str:
    """How a session is addressed in API responses and in the UI."""
    return f"{patient_id}/{session_id}"


class MgmtJobs:
    """Registry of running and failed MGMT jobs, keyed by run and session."""

    def __init__(self) -> None:
        self._jobs: Dict[JobKey, MgmtJobState] = {}
        self._lock = threading.Lock()

    def start(self, run_id: str, patient_id: str, session_id: str,
              work: Callable[[], None]) -> bool:
        """Run `work` in the background; False if this session is already running.

        A previous failure is dropped here, not kept beside the new attempt:
        showing an old reason next to a running job reads as a fresh error.
        """
        key = (run_id, patient_id, session_id)
        with self._lock:
            if (self._jobs.get(key) or MgmtJobState(state="failed")).state == "running":
                return False
            self._jobs[key] = MgmtJobState(state="running")
        threading.Thread(target=self._run, args=(key, work), daemon=True).start()
        return True

    def states(self, run_id: str) -> Dict[str, MgmtJobState]:
        with self._lock:
            return {
                session_key(patient, session): state
                for (run, patient, session), state in self._jobs.items()
                if run == run_id
            }

    def _run(self, key: JobKey, work: Callable[[], None]) -> None:
        try:
            work()
        except Exception as exc:  # noqa: BLE001 — a thread's failure must reach the doctor
            logger.warning("MGMT job %s failed: %s", key, exc)
            with self._lock:
                self._jobs[key] = MgmtJobState(state="failed", error=str(exc) or type(exc).__name__)
            return
        with self._lock:
            self._jobs.pop(key, None)  # The report on disk is the record now.


#: Process-wide registry; the API holds no other job state.
mgmt_jobs = MgmtJobs()
