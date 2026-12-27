"""Keeps track of how far long jobs have come, for the bar in the window.

A job is opened where the work starts. The code that does the work marks out its share of
the job and reports from inside its loops, without knowing which job it's part of.
"""
import contextlib
import threading
import time

_guard, _jobs, _here = threading.Lock(), [], threading.local()


@contextlib.contextmanager
def job(text):
    """A piece of work with its own bar, unless this thread is already showing one."""
    if getattr(_here, "job", None):
        yield
        return
    mine = {"text": text, "part": 0.0, "began": time.monotonic()}
    _here.job, _here.range = mine, (0.0, 1.0)
    with _guard:
        _jobs.append(mine)
    try:
        yield
    finally:
        _here.job = None
        with _guard:
            _jobs.remove(mine)


@contextlib.contextmanager
def span(start, end):
    """What's reported in here counts as this stretch of the work around it."""
    if not getattr(_here, "job", None):
        yield
        return
    low, high = outer = _here.range
    _here.range = low + (high - low) * start, low + (high - low) * end
    at(0)
    try:
        yield
        at(1)
    finally:
        _here.range = outer


def at(part):
    """Report how much of the current stretch is done, from 0 to 1. It never goes back."""
    mine = getattr(_here, "job", None)
    if mine:
        low, high = _here.range
        mine["part"] = max(mine["part"], low + (high - low) * min(max(part, 0), 1))


def steps(items):
    """Go through a list, reporting along the way."""
    items = list(items)
    for i, item in enumerate(items):
        with span(i / len(items), (i + 1) / len(items)):
            yield item


def jobs():
    """What's running: [{"text", "part", "left" in seconds or None}, ...]."""
    out, now = [], time.monotonic()
    with _guard:
        for j in _jobs:
            spent, left = now - j["began"], None
            if spent < 1:
                continue                       # over before anyone could read it
            if j["part"] > 0.12 and spent > 4:
                left = spent * (1 - j["part"]) / j["part"]
                left = max(5, 5 * round(left / 5)) if left < 60 else 30 * round(left / 30)
            if not any(j["text"] == o["text"] for o in out):
                out.append({"text": j["text"], "part": round(j["part"], 2), "left": left})
    return out
