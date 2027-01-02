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
# Per-thread request state: FastAPI runs sync handlers in a thread pool, so
# concurrent searches sharing one global state clobber each other (a second
# begin() erases the first trail; its end() deactivates stages still running).
# The UI polls from a different worker thread than the search itself, so
# get_status falls back to the most recently started active request.
_STATES: dict[int, dict] = {}


def _blank_state() -> dict:
    return {"active": False, "query": "", "stage": "", "key": "",
            "stage_at": 0.0, "started": 0.0, "order": [], "done": []}


def begin(query: str, shape: str) -> None:
    """Open a request's progress window (the UI shows it while active)."""
    with _LOCK:
        st = _STATES.get(threading.get_ident())
        if st is None:
            st = _blank_state()
            _STATES[threading.get_ident()] = st
        st.update(active=True, query=query, stage="", key="",
                  stage_at=0.0, started=time.time(),
                  order=list(ORDERS.get(shape, ORDERS["plain"])), done=[])


def end() -> None:
    with _LOCK:
        st = _STATES.get(threading.get_ident())
        if st is None:
            return  # end() without begin(): nothing of ours to close
        _record_locked(st)
        st.update(active=False, stage="", key="")


def set_shape(shape: str) -> None:
    """Swap the expected stage order mid-request (e.g. agentic synthesis
    failed and the run degrades to single-pass). Completed stages are kept."""
    with _LOCK:
        st = _STATES.get(threading.get_ident())
        if st is not None:
            st["order"] = list(ORDERS.get(shape, ORDERS["plain"]))


@contextmanager
def stage(label: str, key: str):
    """Mark the current stage; records the previous stage's duration into the
    rolling history and the visible trail. No-op outside a begin()/end()
    window so background calls never fake progress."""
    with _LOCK:
        st = _STATES.get(threading.get_ident())
        active = st is not None and st["active"]
        if active:
            if st["key"]:
                _record_locked(st)
            st.update(stage=label, key=key, stage_at=time.time())
    if not active:
        yield
        return
    try:
        yield
    finally:
        with _LOCK:
            st = _STATES.get(threading.get_ident())
            if st is not None and st["key"] == key:
                _record_locked(st)
                # keep the label visible during the gap until the next stage
                # starts, so the UI never flickers to a bare "working"
                st.update(stage=label, key="", stage_at=0.0)


def _record_locked(st: dict) -> None:
    if st["key"] and st["stage_at"]:
        dur = time.time() - st["stage_at"]
        _HISTORY[st["key"]].append(dur)
        st["done"].append({"label": st["stage"], "key": st["key"],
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
        st = _STATES.get(threading.get_ident())
        if st is None or not st["active"]:
            # UI polling runs in a different worker thread than the search:
            # fall back to the most recently started active request
            candidates = [s for s in _STATES.values() if s["active"]]
            st = max(candidates, key=lambda s: s["started"]) if candidates else None
        if st is None:
            return {"active": False, "stage": "", "query": "", "eta_s": None,
                    "done": [], "order": []}
        now = time.time()
        cur = st["key"] or None
        if st["key"]:
            stage_elapsed = round(now - st["stage_at"], 1)
        else:
            stage_elapsed = st["done"][-1]["dur_s"] if st["done"] else 0.0
        stats = {k: _avg(k) for k in st["order"]}
        return {
            "active": True,
            "stage": st["stage"] or "working",
            "query": st["query"],
            "started_at": st["started"],
            "elapsed_s": round(now - st["started"], 1),
            "stage_elapsed_s": stage_elapsed,
            "eta_s": eta_estimate(st["order"],
                                  [d["key"] for d in st["done"]],
                                  stats, cur, stage_elapsed),
            "done": list(st["done"]),
            "order": list(st["order"]),
        }