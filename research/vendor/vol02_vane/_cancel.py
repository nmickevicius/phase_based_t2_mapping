"""Cooperative per-job cancellation, including reconstruction thread pools."""
from contextlib import contextmanager
from contextvars import ContextVar
import threading
from time import monotonic


class JobCancelled(Exception):
    """The user stopped this reconstruction at a safe checkpoint."""


class JobControls:
    """Atomic queue lifecycle shared with spawned workers.

    Removed entries remain tombstones so workers can skip them without draining
    or reordering the multiprocessing queue.
    """
    def __init__(self, manager):
        self.states = manager.dict()
        self.lock = manager.RLock() if hasattr(manager, "RLock") else threading.RLock()

    def register(self, job_id):
        with self.lock:
            self.states[job_id] = "queued"

    def claim(self, job_id):
        with self.lock:
            if self.states.get(job_id, "queued") != "queued":
                return False
            self.states[job_id] = "running"
            return True

    def request(self, job_id):
        with self.lock:
            state = self.states.get(job_id)
            if state not in ("queued", "running", "stopping"):
                raise ValueError("This job has already finished.")
            state = "removed" if state == "queued" else "stopping"
            self.states[job_id] = state
            return state

    def finish(self, job_id, status):
        with self.lock:
            if status == "done" and self.states.get(job_id) == "stopping":
                raise JobCancelled("Stopped by user")
            self.states[job_id] = status


class CancellationToken:
    def __init__(self, controls, job_id):
        self.controls, self.job_id = controls, job_id
        self.next_poll = 0.
        self.cancelled = False
        self.lock = threading.Lock()

    def check(self, force=False):
        with self.lock:
            now = monotonic()
            if not self.cancelled and (force or now >= self.next_poll):
                self.cancelled = self.controls.states.get(self.job_id) == "stopping"
                self.next_poll = now + .05
            if self.cancelled:
                raise JobCancelled("Stopped by user")


_current = ContextVar("vanetorch_cancellation", default=None)
_tokens = []
_registry_lock = threading.RLock()


def _token():
    token = _current.get()
    if token is None and _tokens:
        # Autograd and DICOM pool threads do not inherit ContextVars. Each queue
        # worker processes a single job, so its token is unambiguous.
        with _registry_lock:
            token = _tokens[0] if len(_tokens) == 1 else None
    return token


def check_cancelled(*, force=False):
    """Stop at a safe boundary; a cheap no-op outside queue reconstructions."""
    token = _token()
    if token is not None:
        token.check(force)


def complete_job():
    """Atomically resolve a stop racing with successful completion."""
    token = _token()
    if token is not None:
        token.controls.finish(token.job_id, "done")


@contextmanager
def cancellation_scope(token):
    context = _current.set(token)
    if token is not None:
        with _registry_lock:
            _tokens.append(token)
    try:
        yield
    finally:
        if token is not None:
            with _registry_lock:
                _tokens.remove(token)
        _current.reset(context)
