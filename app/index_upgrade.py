"""Shadow re-index: build the replacement index locally, swap it in on restart.

When a schema upgrade (or any forced re-ingest) needs a full re-index, the app
must not rewrite the live DB in place — especially not when the index lives in
a cloud-synced folder (Google Drive/iCloud), where rewriting a multi-GB hot
SQLite DB is a corruption risk. Instead:

  launch:  live schema version < SCHEMA_VERSION?
             ready shadow present   -> swap it in (atomic, at startup)
             building (pid alive)   -> leave it alone; UI shows progress
             building (pid dead)    -> resume the build (staging is resumable)
             none / failed          -> start a build:
                 a child process writes a FULL index into
                 <index_backup_dir>/staging/  (local disk, NOT the library)
                 the live app keeps serving the OLD index, frozen read-only
  done:    WAL checkpoint -> manifest "ready" -> UI badge "restart to apply"
  restart: swap (copy -> atomic replace), old DB+npz -> backup-<ts>/,
           model cache moved over, staging cleaned

The swap is crash-safe: the new copy is verified before the old DB is moved
aside, the replace is atomic on the target filesystem, and a leftover
books.db.prev from an interrupted swap is recovered or retried at startup.
The worker is a child process on purpose: the running app serves the old DB
while the child builds the new one — two DBs can't share one process's
module-level path globals.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from . import config, store

STATE_OK = "ok"
STATE_UPGRADE_NEEDED = "upgrade_needed"
STATE_BUILDING = "building"
STATE_READY = "ready"
STATE_FAILED = "failed"

_DETAIL = {
    STATE_OK: "",
    STATE_UPGRADE_NEEDED: "index upgrade pending",
    STATE_BUILDING: ("building the new index in the background; the library is "
                     "read-only until it is applied"),
    STATE_READY: "new index ready — restart the app to apply it",
    STATE_FAILED: "index build failed — see the staging worker log",
}


def log(msg: str) -> None:
    print(f"[book-finder:reindex] {msg}", flush=True)


# ---------------------------------------------------------------------------
# locations
# ---------------------------------------------------------------------------

def backup_base() -> Path:
    return Path(config.INDEX_BACKUP_DIR).expanduser()


def staging_dir() -> Path:
    return backup_base() / "staging"


def manifest_path() -> Path:
    return staging_dir() / "state.json"


def _write_manifest(**fields) -> None:
    man = read_manifest() or {}
    man.update(fields)
    staging_dir().mkdir(parents=True, exist_ok=True)
    manifest_path().write_text(json.dumps(man))


def read_manifest() -> dict | None:
    try:
        return json.loads(manifest_path().read_text())
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# state machine
# ---------------------------------------------------------------------------

def live_schema_version() -> int | None:
    """schema_version stamped in the LIVE db. None = no db at all (fresh
    install) or unreadable (don't block serving). A db WITHOUT the key is the
    legacy baseline (v1) — that's an upgrade, not 'no version'."""
    db = config.RAG_DIR / "books.db"
    if not db.exists():
        return None
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            row = conn.execute(
                "SELECT value FROM meta WHERE key='schema_version'").fetchone()
        finally:
            conn.close()
        return int(row[0]) if row else 1
    except Exception:
        return None


def _pid_alive(pid: int) -> bool:
    """POSIX-only liveness probe. On Windows os.kill has no safe 'signal 0'
    semantics (0 == CTRL_C_EVENT there), so Windows liveness falls back to the
    manifest heartbeat (the worker rewrites it every ~30s)."""
    if pid <= 0 or os.name == "nt":
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, just not ours


_BUILDER_STALE_SECONDS = 120  # worker heartbeat is ~30s; 4x margin


def _manifest_fresh() -> bool:
    try:
        return (time.time() - manifest_path().stat().st_mtime
                < _BUILDER_STALE_SECONDS)
    except OSError:
        return False


def _retry_io(op, *args, attempts: int = 5):
    """Windows can briefly report a just-closed file as 'in use' (WinError
    32); retry briefly instead of failing a swap. On POSIX one attempt
    suffices, so this is harmless there."""
    for i in range(attempts):
        try:
            return op(*args)
        except OSError:
            if i == attempts - 1:
                raise
            time.sleep(0.2 * (i + 1))


def get_state() -> str:
    live = live_schema_version()
    if live is None or live >= store.SCHEMA_VERSION:
        return STATE_OK
    man = read_manifest()
    if man:
        if man.get("state") == STATE_READY and (staging_dir() / "books.db").exists():
            return STATE_READY
        if (man.get("state") == STATE_BUILDING
                and (_pid_alive(int(man.get("pid") or 0)) or _manifest_fresh())):
            return STATE_BUILDING
    return STATE_UPGRADE_NEEDED


def get_status_public() -> dict:
    state = get_state()
    out = {"state": state, "detail": _DETAIL.get(state, "")}
    if state == STATE_BUILDING:
        man = read_manifest() or {}
        out["done"] = man.get("done")
        out["total"] = man.get("total")
    return out


# ---------------------------------------------------------------------------
# startup orchestration
# ---------------------------------------------------------------------------

def prepare_at_startup() -> str:
    """Run BEFORE store.init_db() touches anything. Returns the state the app
    should serve under (readonly is derived from it by the caller)."""
    recover_interrupted_swap()
    state = get_state()
    if state == STATE_READY:
        apply_ready_shadow()
        return STATE_OK  # swapped; the live db is new and stamped
    if state == STATE_BUILDING:
        return STATE_BUILDING
    if state == STATE_UPGRADE_NEEDED:
        start_shadow_build()
        return STATE_BUILDING
    return STATE_OK


def recover_interrupted_swap() -> None:
    """A books.db.prev left behind means the last swap died midway: either the
    new index never landed (restore the old) or the backup move failed (retry
    it). Both cases are safe to resolve at startup, before serving."""
    rag = config.RAG_DIR
    prev = rag / "books.db.prev"
    if not prev.exists():
        return
    live = rag / "books.db"
    if not live.exists():
        _retry_io(Path.rename, prev, live)
        # The rename broke the WAL sidecar pairing: reattach -wal to the
        # renamed file so SQLite recovers any commits still in it, then fold
        # them in. A stale -shm is rebuilt by SQLite and only confuses — drop
        # it. (Leaving mismatched sidecars next to a WAL-mode main file makes
        # some SQLite builds fail the next open with a disk I/O error.)
        wal = rag / "books.db.prev-wal"
        if wal.exists():
            _retry_io(Path.rename, wal, rag / "books.db-wal")
        shm = rag / "books.db.prev-shm"
        if shm.exists():
            shm.unlink()
        try:
            conn = sqlite3.connect(live)
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                conn.close()
        except sqlite3.Error:
            pass  # best effort; the DB is usable even if the WAL was junk
        log("recovered interrupted swap: restored books.db from books.db.prev")
    else:
        log("finishing previous swap: moving stale books.db.prev to backup")
        _move_to_backup(prev, "books.db")
        for suf in ("-wal", "-shm"):
            side = rag / f"books.db.prev{suf}"
            if side.exists():
                side.unlink()  # orphaned sidecars of the already-swapped DB
    npz_prev = rag / "vectors.npz.prev"
    if npz_prev.exists():
        _move_to_backup(npz_prev, "vectors.npz")


def apply_ready_shadow() -> None:
    """Swap the finished staging index into the live RAG_DIR. Crash-safe
    ordering: copy+verify the new DB first, then rename the old aside (same
    fs, instant), then atomically replace. Old files go to a timestamped
    backup dir; if that copy fails they stay in place (retried at next
    startup by recover_interrupted_swap)."""
    rag = config.RAG_DIR
    staging = staging_dir()
    src_db = staging / "books.db"
    if not src_db.exists():
        raise RuntimeError(f"shadow index missing at {src_db}")
    _checkpoint(src_db)  # fold WAL into the main file so the copy is complete
    _verify_db(src_db)

    new_tmp = rag / ".books.db.new"
    log(f"applying new index: copying {src_db.stat().st_size / 1e6:.0f} MB ...")
    _copy_file(src_db, new_tmp)
    _verify_db(new_tmp)

    live_db = rag / "books.db"
    prev = rag / "books.db.prev"
    if prev.exists():
        # recovery should have handled this; if it is still here, back it up
        # rather than delete — never destroy an old index
        _move_to_backup(prev, "books.db")
        if prev.exists():
            raise RuntimeError("old index could not be moved aside safely; aborting swap")
    if live_db.exists():
        # fold any WAL into the main file first: the moved-aside copy must be
        # complete, and the new db must not inherit orphaned -wal/-shm sidecars
        _checkpoint(live_db)
        _retry_io(Path.rename, live_db, prev)
        for suffix in ("-wal", "-shm"):
            side = rag / f"books.db{suffix}"
            if side.exists():
                side.unlink()
    _retry_io(os.replace, new_tmp, live_db)
    log("new index in place")

    # vectors.npz: the staged one if the build produced it, else drop the
    # stale one (it belongs to the old db; the app rebuilds locally on demand)
    src_npz = staging / "vectors.npz"
    live_npz = rag / "vectors.npz"
    old_npz_prev = rag / "vectors.npz.prev"
    if src_npz.exists():
        _copy_file(src_npz, rag / ".vectors.npz.new")
        if live_npz.exists():
            _retry_io(Path.rename, live_npz, old_npz_prev)
        _retry_io(os.replace, rag / ".vectors.npz.new", live_npz)
    elif live_npz.exists():
        _retry_io(Path.rename, live_npz, old_npz_prev)

    # model cache: the staged copy is complete (the worker downloaded it)
    src_model = staging / "model_cache"
    if src_model.exists():
        live_model = rag / "model_cache"
        if live_model.exists():
            shutil.rmtree(live_model)
        shutil.copytree(src_model, live_model)

    _move_to_backup(prev, "books.db")
    if old_npz_prev.exists():
        _move_to_backup(old_npz_prev, "vectors.npz")
    shutil.rmtree(staging, ignore_errors=True)
    log("swap complete; old index moved to backup, staging cleaned")


def _move_to_backup(path: Path, what: str) -> None:
    if not path.exists():
        return
    dst_dir = backup_base() / time.strftime("backup-%Y%m%d-%H%M%S")
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / path.name
    try:
        shutil.move(str(path), str(dst))  # cross-fs: copy + delete
        log(f"old {what} moved to {dst}")
    except (OSError, shutil.Error) as e:
        log(f"WARNING: could not move {what} to backup ({e}); left in place")


def _copy_file(src: Path, dst: Path) -> None:
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        shutil.copyfileobj(fi, fo, length=8 * 1024 * 1024)
        fo.flush()
        os.fsync(fo.fileno())


def _verify_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute("SELECT COUNT(*) FROM books").fetchone()
        row = conn.execute(
            "SELECT value FROM meta WHERE key='schema_version'").fetchone()
        if not row or int(row[0]) != store.SCHEMA_VERSION:
            raise RuntimeError("staged index version mismatch")
    finally:
        conn.close()


def _checkpoint(db: Path) -> None:
    conn = sqlite3.connect(db)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()


def start_shadow_build() -> None:
    """Launch the staging build as a child process. RAG_DIR is redirected to
    the staging dir via env; BOOKS_DIR stays the real library (inherited)."""
    staging = staging_dir()
    staging.mkdir(parents=True, exist_ok=True)
    # reuse an existing local model cache if we have one (avoids re-downloading)
    real_model = config.RAG_DIR / "model_cache"
    if real_model.exists() and not (staging / "model_cache").exists():
        shutil.copytree(real_model, staging / "model_cache")
    env = {**os.environ, "RAG_DIR": str(staging)}
    log_file = open(staging / "worker.log", "ab")
    proc = subprocess.Popen(
        [sys.executable, "-m", "app.index_upgrade"],
        cwd=str(config.PROJECT_ROOT), env=env,
        stdout=log_file, stderr=subprocess.STDOUT,
    )
    _write_manifest(state=STATE_BUILDING, pid=proc.pid,
                    started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    schema_version=store.SCHEMA_VERSION)
    log(f"shadow re-index started (pid {proc.pid}) -> {staging}")


# ---------------------------------------------------------------------------
# worker (child process: python -m app.index_upgrade, RAG_DIR=staging)
# ---------------------------------------------------------------------------

def run_worker() -> None:
    """Build the full index into the staging RAG_DIR. Resumable: the ingest
    diffs against the staging db, so a killed build continues where it
    stopped instead of starting over."""
    from . import ingest
    _write_manifest(state=STATE_BUILDING, pid=os.getpid(),
                    started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    schema_version=store.SCHEMA_VERSION)
    store.init_db()  # staging db at the current schema version
    job = ingest.JOB
    if not job.start(full=False):
        _write_manifest(state=STATE_FAILED, error="ingest job refused to start")
        log("worker: ingest job refused to start")
        return
    while job.is_running():
        st = job.status
        _write_manifest(done=st.get("done"), total=st.get("total"))
        time.sleep(30)
    st = job.status
    if st.get("state") == "done":
        _checkpoint(config.RAG_DIR / "books.db")
        _write_manifest(state=STATE_READY,
                        finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        log("worker: shadow re-index complete")
    else:
        _write_manifest(state=STATE_FAILED, error=str(st.get("message", ""))[:300])
        log(f"worker: shadow re-index failed: {st.get('message')}")


if __name__ == "__main__":
    run_worker()