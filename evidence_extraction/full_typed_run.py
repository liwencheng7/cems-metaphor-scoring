"""Evaluate the typed evidence candidate in the original grouped outer folds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from transformers import AutoTokenizer

from score_aes import connect, dump, key_for, predict, read_task
from typed_evidence import extract_typed


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def checkpoint(db, jobs, work, task, phase, workers):
    def retry(job):
        key, payload = job
        for attempt in range(3):
            try:
                return key, work(payload), None
            except Exception as exc:
                if attempt == 2:
                    return key, None, repr(exc)
                time.sleep(2 ** attempt)

    seen = {row[0] for row in db.execute("SELECT key FROM records")}
    pending = [(k, p) for k, p in jobs if k not in seen]
    print(task, phase, f"{len(jobs) - len(pending)}/{len(jobs)} cached", flush=True)
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(pending), 192):
            for k, response, error in pool.map(retry, pending[start:start+192]):
                if error:
                    print(task, k, error, flush=True)
                    failed += 1
                else:
                    db.execute("INSERT INTO records VALUES (?,?)", (k, dump(response)))
            db.commit()
            print(task, phase, f"{min(start+192,len(pending))}/{len(pending)} processed, {failed} failed", flush=True)
            if failed >= 20:
                break
    if failed:
        raise RuntimeError(f"{task} {phase} interrupted: {failed} failed requests; cache retained")


def run(args, task, digits):
    old = args.source
    source, data, rows = read_task(old, task)
    out = args.target / "output"
    out.mkdir(exist_ok=True)
    old_db = old / "output" / (task + ".sqlite")
    old_id = (old / "output" / "model_identity.txt").read_text()
    manifest_sha = hashlib.sha256((args.model_dir / "download_manifest.json").read_bytes()).hexdigest()
    assert f"model_manifest_sha256={manifest_sha}" in old_id
    (out / "model_identity.txt").write_text(old_id)
    scripts = (Path(__file__), Path(__file__).with_name("typed_evidence.py"))
    digest = hashlib.sha256(source + old_db.read_bytes() + manifest_sha.encode()
                            + b"".join(p.read_bytes() for p in scripts)).hexdigest()
    dims = data["dimensions"]
    with closing(readonly(old_db)) as reference, closing(connect(out / (task + ".sqlite"))) as db:
        old_fp = db.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()
        if old_fp and old_fp[0] != digest:
            raise RuntimeError("Source data, prior cache or prompts changed. Use a fresh run directory.")
        if not old_fp:
            db.execute("INSERT INTO meta VALUES ('fingerprint', ?)", (digest,))
            unchanged = reference.execute(
                "SELECT key,payload FROM records WHERE key LIKE 'rubric/%' OR key LIKE 'autoscore/%' OR key LIKE 'rulers/%'"
            )
            db.executemany("INSERT INTO records VALUES (?,?)", unchanged)
            db.commit()
        assert db.execute("SELECT count(*) FROM records WHERE key LIKE 'rubric/%'").fetchone()[0] == len(data["roles"]) * len(dims)

        if args.smoke:
            selected_ids = {row["id"] for row in data["rows"][:4]}
            roles = [r for r in data["roles"] if r["id"] in selected_ids and r["outer"] == r["fold"]]
        else:
            selected_ids = rows.keys()
            roles = data["roles"]

        def extract(identifier):
            document = rows[identifier]["text"]
            result = {}
            for dim in dims:
                evidence, reason = extract_typed(args.url, args.model, document, dim)
                result[dim] = {"card": evidence, "reason": reason}
            return result

        extract_jobs = [("extract/" + r["id"], r["id"]) for r in data["rows"] if r["id"] in selected_ids]
        checkpoint(db, extract_jobs, extract, task, "typed extraction", args.workers)
        extracted = {key[8:]: json.loads(v) for key, v in
                     db.execute("SELECT key,payload FROM records WHERE key LIKE 'extract/%'")}
        existing = {k for k, in db.execute("SELECT key FROM records WHERE key LIKE 'evidence/%'")}
        jobs = []
        fallback = []
        for role in roles:
            for dim in dims:
                key = key_for("evidence", role, dim)
                if key in existing:
                    continue
                card = extracted[role["id"]][dim]["card"]
                if card is not None:
                    jobs.append((key, (role, dim, card)))
                else:
                    rubric_key = key_for("rubric", role, dim)
                    raw, = db.execute("SELECT payload FROM records WHERE key=?", (rubric_key,)).fetchone()
                    fallback.append((key, raw))
        db.executemany("INSERT INTO records VALUES (?,?)", fallback)
        db.commit()
        print(task, "reused rubric probabilities for", len(fallback), "new abstentions", flush=True)

        def score(payload):
            role, dim, card = payload
            return predict(args.url, args.model, rows[role["id"]], role, dim, "evidence", {dim: card}, digits)

        checkpoint(db, jobs, score, task, "typed scoring", args.workers)
        actual, = db.execute("SELECT count(*) FROM records").fetchone()
        target = len(selected_ids) + (3 * len(data["roles"]) + len(roles)) * len(dims)
        assert actual == target, (actual, target)
        print(task, "complete", actual, "records", flush=True)


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--source", type=Path, required=True)
    pa.add_argument("--target", type=Path, required=True)
    pa.add_argument("--model-dir", type=Path, required=True)
    pa.add_argument("--url", default="http://127.0.0.1:8149/v1")
    pa.add_argument("--model", default="cems-qwen14-awq")
    pa.add_argument("--workers", type=int, default=48)
    pa.add_argument("--smoke", action="store_true")
    pa.add_argument("task", nargs="+", choices=("wang", "cogmed"))
    args = pa.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    toks = [tokenizer.encode(str(n), add_special_tokens=False) for n in range(1, 6)]
    assert all(len(p) == 1 for p in toks) and len({p[0] for p in toks}) == 5
    for task in args.task:
        run(args, task, [p[0] for p in toks])


if __name__ == "__main__":
    main()
