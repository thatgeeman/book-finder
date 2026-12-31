"""End-to-end smoke test against a small fixture corpus.

Usage:
    BOOKS_DIR=/path/to/test-corpus RAG_DIR=/tmp/rag-test .venv/bin/python tests/smoke_test.py

Verifies: scan/diff, PDF+EPUB ingestion, .rag exclusion, semantic search quality,
re-sync picking up changes, and user-managed manual tags surviving re-ingestion.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import store  # noqa: E402
from app.ingest import JOB, compute_diff, scan_files  # noqa: E402
from app.search import search  # noqa: E402

FAILURES = []


def check(name, cond, extra=""):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f" — {extra}" if extra else ""))
    if not cond:
        FAILURES.append(name)


def wait_for_job(timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if JOB.status["state"] in ("done", "error"):
            return JOB.status
        time.sleep(1)
    raise TimeoutError("ingestion did not finish")


def main():
    books_dir = os.environ.get("BOOKS_DIR", "")
    rag_dir = os.environ.get("RAG_DIR", "")
    assert rag_dir and ".rag-test" in rag_dir, "refusing to run without an isolated RAG_DIR"
    print(f"corpus: {books_dir}\nrag:    {rag_dir}\n")

    print("1. scanning")
    files = scan_files()
    check("finds books", len(files) >= 3, f"{len(files)} files")
    check("no hidden dirs ingested", all(not any(p.startswith(".") for p in f.split("/")) for f in files))

    print("2. ingestion")
    store.init_db()
    assert JOB.start(full=True), "job did not start"
    st = wait_for_job()
    print(f"     state={st['state']} ok={st['ok']} failed={st['failed']} errors={st['errors'][:2]}")
    check("ingestion done", st["state"] == "done")
    check("no failures", st["failed"] == 0)
    stats = store.stats()
    check("chunks created", stats["chunks"] > 50, f"{stats['chunks']} chunks from {stats['books']} books")

    print("3. semantic search")
    probes = {
        "gradient descent optimization": ["optimization"],
        "gaussian mixture models": ["pattern recognition"],
        "causal inference": ["causal"],
        "vector embeddings": [],
    }
    for q, expected_any in probes.items():
        res = search(q, k=5)
        tops = [r["book_title"].lower() for r in res["results"]]
        ok = len(res["results"]) > 0
        if expected_any:
            ok = ok and any(any(e in t for e in expected_any) for t in tops[:2])
        check(
            f"query '{q}'",
            ok,
            f"top: {res['results'][0]['book_title'][:40]} § {res['results'][0]['chapter'][:40]}"
            + (f" pp.{res['results'][0]['page_start']}" if res["results"][0]["page_start"] else "")
            if res["results"] else "no results",
        )
        assert res["ms"] >= 0

    print("4. chapter metadata")
    res = search("bayesian probability", k=8)["results"]
    has_pages = any(r["page_start"] for r in res if r["format"] == "pdf")
    real_chapters = any(
        not r["chapter"].startswith("Pages ") for r in res if r["format"] == "pdf"
    )
    check("pdf results carry page numbers", has_pages)
    check("pdf results use TOC chapter titles", real_chapters,
          res[0]["chapter"][:60] if res else "")

    print("5. incremental resync")
    diff = compute_diff()
    check("clean after ingest", not diff["new"] and not diff["changed"],
          f"new={len(diff['new'])} changed={len(diff['changed'])}")
    probe = next(iter(scan_files()))
    removed_book = Path(books_dir) / probe
    renamed = removed_book.with_name(f"__renamed{os.getpid()}" + removed_book.suffix)
    try:
        removed_book.rename(renamed)
        diff = compute_diff()
        check("rename = 1 new + 1 missing",
              len(diff["new"]) == 1 and len(diff["missing"]) == 1, str(diff))
    finally:
        renamed.rename(removed_book)
    diff = compute_diff()
    check("restored", not diff["new"] and not diff["missing"])

    print("6. .rag exclusion")
    check("rag dir not scanned", all(not f.startswith(".rag") for f in scan_files()))

    print("7. re-ingest + search after id churn (rowid/row-index regression)")
    import fitz
    probe = Path(books_dir) / "zz_regression_probe.pdf"
    body = ("zzqwyblor flux capacitor regression token. " * 20)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(72, 72, 540, 720), body, fontsize=10)
    doc.save(str(probe))
    doc.close()
    JOB.start(full=False)
    st = wait_for_job()
    check("re-ingest ok", st["state"] == "done" and st["failed"] == 0)
    res = search("zzqwyblor", k=5)
    hit = any("zz_regression_probe" in (r.get("rel_path") or "") for r in res["results"])
    check("new book searchable after id churn", hit,
          f"top={res['results'][0]['book_title'] if res['results'] else 'none'}")

    print("8. manual tags (user-added, separate from auto topic tags)")
    probe_rel = "zz_regression_probe.pdf"

    def listed(rel):
        return next(d for d in store.list_documents_paged(page=0, per_page=100)["docs"]
                    if d["rel_path"] == rel)

    check("add normalizes case/whitespace",
          store.add_book_manual_tag(probe_rel, "  Flux   Capacitor ") == ["flux capacitor"])
    check("duplicate add is idempotent",
          store.add_book_manual_tag(probe_rel, "flux capacitor") == ["flux capacitor"])
    check("listed via documents API",
          listed(probe_rel)["manual_tags"] == ["flux capacitor"],
          str(listed(probe_rel).get("manual_tags")))
    try:
        store.add_book_manual_tag(probe_rel, "   ")
        check("empty tag rejected", False)
    except ValueError:
        check("empty tag rejected", True)
    check("unknown book -> None", store.add_book_manual_tag("missing.pdf", "x") is None)
    check("theme filter matches manual tag",
          any("zz_regression_probe" in r["rel_path"] for r in
              search("zzqwyblor", k=5, filters={"themes": ["flux capacitor"]})["results"]))

    # re-ingest the file: auto tags are recomputed, manual tags must survive
    probe = Path(books_dir) / probe_rel
    os.utime(probe, (time.time() + 500, time.time() + 500))
    JOB.start(full=False)
    st = wait_for_job()
    check("re-ingest ok", st["state"] == "done" and st["failed"] == 0)
    check("manual tag survives re-ingest",
          listed(probe_rel)["manual_tags"] == ["flux capacitor"])
    check("remove is case-insensitive",
          store.remove_book_manual_tag(probe_rel, "FLUX CAPACITOR") == [])
    check("removal persists", listed(probe_rel)["manual_tags"] == [])

    print("9. reference drawer rendering")
    from app.main import _linkify_refs
    refs = [{"n": 1, "rel_path": probe_rel, "chapter": "Pages 1",
             "page_start": 1, "page_end": 2, "snippet": "zzqwyblor <b>"}]
    rendered = _linkify_refs("[1] hello", refs)
    check("citation carries drawer data",
          'data-act="ref"' in rendered and f'data-path="{probe_rel}"' in rendered
          and "data-ref=" in rendered, rendered[:140])
    check("snippet escaped inside data-ref", "&lt;b&gt;" in rendered)
    plain = _linkify_refs("[1] hi", [{"n": 1}])
    check("ref without path stays a plain anchor",
          "data-act" not in plain and 'href="#bfref-1"' in plain)
    doc = store.get_document(probe_rel)
    check("entry row shape", bool(doc) and doc["chunks"] > 0 and doc["manual_tags"] == [])
    check("unknown entry -> None", store.get_document("nope.pdf") is None)

    print("10. plan_meta backfill from stored searches")
    chunks = store.chunk_count()
    bq = "smoke backfill probe query"
    groups = [{"book_id": 1, "book_title": "Zz Regression Probe", "authors": "Probe",
               "format": "pdf", "rel_path": probe_rel,
               "chapters": [{"chapter": "Pages 1", "page_start": 1,
                             "page_end": 2, "snippet": "zzqwyblor"}]}]
    store.upsert_search(bq, 5, 1.0, chunks, {"groups": groups}, topics=[])
    store.save_plan({"ts": "2026-01-01T00:00:00+00:00", "base_url": "", "model": "m",
                     "query": bq, "num_refs": 1, "ok": True, "plan": "[1] hello",
                     "chunks_count": chunks})
    store.backfill_plan_meta_from_searches()
    with store.connect() as conn:
        row = conn.execute("SELECT plan_meta FROM plans WHERE query=?", (bq,)).fetchone()
    meta = json.loads(row["plan_meta"]) if row and row["plan_meta"] else {}
    check("backfill reconstructs refs",
          (meta.get("refs") or [{}])[0].get("rel_path") == probe_rel,
          json.dumps(meta)[:120])

    bq2 = "smoke backfill mismatch query"
    groups2 = [{"book_id": 1, "book_title": "Zz Regression Probe", "authors": "",
                "format": "pdf", "rel_path": probe_rel,
                "chapters": [{"chapter": f"Pages {i}", "page_start": i,
                              "snippet": "x"} for i in (1, 2, 3)]}]
    store.upsert_search(bq2, 5, 1.0, chunks, {"groups": groups2}, topics=[])
    store.save_plan({"ts": "2026-01-01T00:00:01+00:00", "base_url": "", "model": "m",
                     "query": bq2, "num_refs": 1, "ok": True, "plan": "[1] x",
                     "chunks_count": chunks})
    store.backfill_plan_meta_from_searches()
    with store.connect() as conn:
        row2 = conn.execute("SELECT plan_meta FROM plans WHERE query=?", (bq2,)).fetchone()
    check("num_refs mismatch skipped", row2["plan_meta"] is None)

    bq3 = "smoke jsonl repair query"
    store.save_plan({"ts": "2026-01-01T00:00:02+00:00", "base_url": "", "model": "m",
                     "query": bq3, "num_refs": 1, "ok": True, "plan": "[1] j",
                     "chunks_count": None})
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
        fh.write(json.dumps({
            "ts": "2026-01-01T00:00:02+00:00", "base_url": "", "model": "m",
            "query": bq3, "num_refs": 1, "ok": True, "plan": "[1] j",
            "chunks_count": chunks,
            "plan_meta": {"refs": [{"n": 1, "rel_path": probe_rel,
                                    "chapter": "Pages 1", "snippet": "zzqwyblor"}]},
        }) + "\n")
        jl = fh.name
    store.backfill_plans_from_jsonl(jl)
    os.unlink(jl)
    with store.connect() as conn:
        row3 = conn.execute("SELECT plan_meta, chunks_count FROM plans WHERE query=?",
                            (bq3,)).fetchone()
    meta3 = json.loads(row3["plan_meta"]) if row3["plan_meta"] else {}
    check("jsonl import repairs missing meta",
          (meta3.get("refs") or [{}])[0].get("rel_path") == probe_rel
          and row3["chunks_count"] == chunks, json.dumps(meta3)[:120])

    print("11. live progress stages + eta")
    from app import progress
    progress.begin("smoke progress query", "plain")
    with progress.stage("embedding query", "embed"):
        pass
    with progress.stage("searching ingested documents", "search"):
        pass
    st = progress.get_status()
    check("stage trail recorded",
          st["active"] and [d["key"] for d in st["done"]] == ["embed", "search"],
          str(st.get("done")))
    progress.end()
    check("inactive after end", progress.get_status()["active"] is False)
    check("eta math (leftover + future stages)",
          progress.eta_estimate(["a", "b"], [], {"a": 2.0, "b": 3.0}, "a", 1.0) == 4.0)
    check("eta unknown without history",
          progress.eta_estimate(["a", "b"], [], {"a": 2.0}, "a", 1.0) is None)
    check("eta clamps negative leftover",
          progress.eta_estimate(["a", "b"], [], {"a": 2.0, "b": 3.0}, "a", 5.0) == 3.0)
    with progress.stage("orphan", "orphan"):
        pass
    check("orphan stage leaves no trail", progress.get_status()["active"] is False)

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} checks: {FAILURES}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
