"""Live pipeline progress + rolling stage timings for the search ETA.

A search request (retrieval, and optionally the agentic plan) is one blocking
call; while it runs the UI polls get_status() and shows the current stage plus
an ETA derived from rolling per-stage averages held in memory. A first run has
no history and reports no estimate rather than a fabricated one.

Stage keys are stable pipeline identifiers; labels are the human-facing text.
Request shapes define which keys to expect, so the ETA only sums stages the
request can still take (a plain search never waits on plan stages)."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager

_MAX_HISTORY = 24  # rolling window per stage key

ORDERS: dict[str, list[str]] = {
    "plain": ["embed", "search"],
    "agentic": ["embed", "search", "plan", "retrieve", "validate", "synthesize"],
    "single": ["embed", "search", "synth1"],
    "enhance": ["match", "synthesize"],
}

_LOCK = threading.Lock()
_HISTORY: dict[str, deque] = defaultdict(lambda: deque(maxlen=_MAX_HISTORY))
_STATE: dict = {"active": False, "query": "", "stage": "", "key": "",
                "stage_at": 0.0, "started": 0.0, "order": [], "done": []}


def begin(query: str, shape: str) -> None:
    """Open a request's progress window (the UI shows it while active)."""
    with _LOCK:
        _STATE.update(active=True, query=query, stage="", key="",
                      stage_at=0.0, started=time.time(),
                      order=list(ORDERS.get(shape, ORDERS["plain"])), done=[])


def end() -> None:
    with _LOCK:
        _record_locked()
        _STATE.update(active=False, stage="", key="")


def set_shape(shape: str) -> None:
    """Swap the expected stage order mid-request (e.g. agentic synthesis
    failed and the run degrades to single-pass). Completed stages are kept."""
    with _LOCK:
        _STATE["order"] = list(ORDERS.get(shape, ORDERS["plain"]))


@contextmanager
def stage(label: str, key: str):
    """Mark the current stage; records the previous stage's duration into the
    rolling history and the visible trail. No-op outside a begin()/end()
    window so background calls never fake progress."""
    with _LOCK:
        active = _STATE["active"]
        if active:
            if _STATE["key"]:
                _record_locked()
            _STATE.update(stage=label, key=key, stage_at=time.time())
    if not active:
        yield
        return
    try:
        yield
    finally:
        with _LOCK:
            if _STATE["key"] == key:
                _record_locked()
                # keep the label visible during the gap until the next stage
                # starts, so the UI never flickers to a bare "working"
                _STATE.update(stage=label, key="", stage_at=0.0)


def _record_locked() -> None:
    if _STATE["key"] and _STATE["stage_at"]:
        dur = time.time() - _STATE["stage_at"]
        _HISTORY[_STATE["key"]].append(dur)
        _STATE["done"].append({"label": _STATE["stage"], "key": _STATE["key"],
                               "dur_s": round(dur, 1)})


def _avg(key: str) -> float | None:
    hist = _HISTORY.get(key)
    return sum(hist) / len(hist) if hist else None


def eta_estimate(order: list[str], done_keys: list[str], stats: dict,
                 current: str | None, stage_elapsed: float) -> float | None:
    """Remaining seconds from per-stage averages: current stage's leftover
    (clamped at zero) plus the not-yet-run stages. None when any stage in the
    remaining path lacks history, so a first run shows no estimate."""
    cur_avg = stats.get(current) if current else None
    future = [k for k in order if k not in done_keys and k != current]
    if cur_avg is None or any(stats.get(k) is None for k in future):
        return None
    return round(max(0.0, cur_avg - stage_elapsed) + sum(stats[k] for k in future), 1)


def get_status() -> dict:
    with _LOCK:
        if not _STATE["active"]:
            return {"active": False, "stage": "", "query": "", "eta_s": None,
                    "done": [], "order": []}
        now = time.time()
        cur = _STATE["key"] or None
        if _STATE["key"]:
            stage_elapsed = round(now - _STATE["stage_at"], 1)
        else:
            stage_elapsed = _STATE["done"][-1]["dur_s"] if _STATE["done"] else 0.0
        stats = {k: _avg(k) for k in _STATE["order"]}
        return {
            "active": True,
            "stage": _STATE["stage"] or "working",
            "query": _STATE["query"],
            "started_at": _STATE["started"],
            "elapsed_s": round(now - _STATE["started"], 1),
            "stage_elapsed_s": stage_elapsed,
            "eta_s": eta_estimate(_STATE["order"],
                                  [d["key"] for d in _STATE["done"]],
                                  stats, cur, stage_elapsed),
            "done": list(_STATE["done"]),
            "order": list(_STATE["order"]),
        }