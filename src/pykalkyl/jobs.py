"""Long-running jobs (optimizer runs, network training) inside the desktop session.

A job reports its progress with `Job.report`. Inside the desktop worker the
report throttles `job_progress` events, answers pending worker requests (the
desktop can ask for `job_status` or send `job_stop`) and raises `JobStopped`
once a stop was requested or the desktop disconnected. Outside the worker the
same calls only keep the history and, if asked, print a progress line, so the
scripts the tools generate run unchanged in plain Python.
"""

import sys
import time

from .studio_files import json_safe

_host = None

# Events and request polling happen at most this often while a job reports.
EVENT_INTERVAL = 0.2
# A printed progress line appears at most this often outside the desktop.
PRINT_INTERVAL = 1.0
# `job_status` returns at most this many history points.
HISTORY_POINTS = 2000


class JobStopped(Exception):
    """The job was stopped by the user or the desktop disconnected."""


def install(host):
    """Register the worker's job host (or None); used by the desktop worker only."""
    global _host
    _host = host


def current_host():
    return _host


def begin(kind, title, total=None, tag=None, verbose=False):
    """Start a job; inside the desktop worker it reports to the desktop."""
    if _host is not None:
        return _host.begin(kind, title, total=total, tag=tag)
    return Job(kind, title, total=total, tag=tag, verbose=verbose)


def _decimate(history, limit=HISTORY_POINTS):
    if len(history) <= limit:
        return list(history)
    stride = -(-len(history) // limit)
    points = history[::stride]
    if points[-1] is not history[-1]:
        points.append(history[-1])
    return points


class Job:
    """Progress record of one job; usable as a context manager."""

    _counter = 0

    def __init__(self, kind, title, total=None, tag=None, verbose=False, emit=None, poll=None, on_close=None):
        Job._counter += 1
        self.id = Job._counter
        self.kind = str(kind)
        self.title = str(title)
        self.total = None if total is None else int(total)
        self.tag = None if tag is None else str(tag)
        self.verbose = bool(verbose)
        self.history = []
        self.step = 0
        self.metrics = {}
        self.status = "running"
        self.summary = {}
        self.stop_requested = False
        self._emit = emit
        self._poll = poll
        self._on_close = on_close
        self._started = time.monotonic()
        self._last_event = 0.0
        self._last_print = 0.0
        self._event("job_started", kind=self.kind, title=self.title, total=self.total, tag=self.tag)

    @property
    def elapsed(self):
        return time.monotonic() - self._started

    def _event(self, name, **fields):
        if self._emit is not None:
            self._emit(name, job=self.id, **fields)

    def request_stop(self):
        self.stop_requested = True

    def report(self, step, **metrics):
        """Record progress at `step`; may raise `JobStopped`."""
        if self.status != "running":
            return
        self.step = int(step)
        clean = json_safe(metrics)
        self.metrics = clean
        self.history.append({"step": self.step, **clean})
        now = time.monotonic()
        last = self.total is not None and self.step >= self.total
        if self._emit is not None and (last or now - self._last_event >= EVENT_INTERVAL):
            self._last_event = now
            self._event("job_progress", step=self.step, total=self.total, elapsed=self.elapsed,
                        metrics=clean, tag=self.tag)
            if self._poll is not None and not self._poll(0):
                self.stop_requested = True
        if self.verbose and (last or now - self._last_print >= PRINT_INTERVAL):
            self._last_print = now
            parts = ", ".join(f"{key}={_short(value)}" for key, value in clean.items())
            total = f"/{self.total}" if self.total is not None else ""
            print(f"[{self.title}] {self.step}{total} {parts}", flush=True)
        if self.stop_requested:
            raise JobStopped("Stopped by the user")

    def status_info(self):
        return {"running": self.status == "running", "job": self.id, "kind": self.kind, "title": self.title,
                "tag": self.tag, "status": self.status, "step": self.step, "total": self.total,
                "elapsed": self.elapsed, "metrics": self.metrics, "history": _decimate(self.history)}

    def finish(self, status="finished", summary=None):
        if self.status != "running":
            return
        self.status = str(status)
        self.summary = json_safe(summary or {})
        try:
            self._event("job_finished", status=self.status, summary=self.summary, elapsed=self.elapsed,
                        tag=self.tag)
            if self.verbose:
                print(f"[{self.title}] {self.status} after {self.elapsed:.1f} s", flush=True)
        finally:
            if self._on_close is not None:
                self._on_close(self)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.finish("finished", self.summary)
        elif issubclass(exc_type, JobStopped):
            self.finish("stopped", self.summary)
        else:
            self.finish("failed", {"error": f"{exc_type.__name__}: {exc}"})
        return False


def _short(value):
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


class JobHost:
    """Owns the running job inside the desktop worker.

    `poll(timeout)` handles at most one pending worker request and returns
    False when the desktop has disconnected. `send_event(frame)` writes an
    event frame.
    """

    def __init__(self, worker, poll, send_event):
        self.worker = worker
        self._poll = poll
        self._send_event = send_event
        self.job = None
        self.last = None

    @property
    def running(self):
        return self.job is not None

    def _event(self, name, **fields):
        sys.stdout.flush()
        sys.stderr.flush()
        from .worker import PROTOCOL_VERSION

        self._send_event({"v": PROTOCOL_VERSION, "event": name, **fields})

    def begin(self, kind, title, total=None, tag=None):
        if self.job is not None:
            raise RuntimeError("Another job is already running in this session")
        self.job = Job(kind, title, total=total, tag=tag, emit=self._event, poll=self._poll,
                       on_close=self._closed)
        return self.job

    def _closed(self, job):
        if self.job is job:
            self.last = job
            self.job = None

    def stop(self):
        if self.job is None:
            raise ValueError("No job is running")
        self.job.request_stop()

    def status(self):
        if self.job is not None:
            return self.job.status_info()
        if self.last is not None:
            return self.last.status_info()
        return {"running": False}
