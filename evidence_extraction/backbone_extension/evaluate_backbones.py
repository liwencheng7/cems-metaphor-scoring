"""Re-fit the same fold-local CEMS on each alternative model's probabilities."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from evaluate_aes import calibrate
from evidence_replay import cems
from fusion_reference import neighbor_features
from score_aes import key_for, read_task


def run(root, model_root, task, model_name):
    _, data, _ = read_task(root, task)
    rows, dims = data["rows"], data["dimensions"]
    cards = json.loads((root / "assets" / "typed" / f"{task}.json").read_bytes())
    gold = np.array([r["gold"] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    assert all(np.unique(folds[groups == g]).size == 1 for g in np.unique(groups))
    emb = np.load(root / "assets" / "input" / task / "frozen.npy").astype(float)
    score_path = model_root / "scores" / f"{task}.sqlite"
    with closing(sqlite3.connect(score_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        records = {k: json.loads(v) for k, v in db.execute("SELECT key,payload FROM records")}
    registry = {(r["outer"], r["id"]): r for r in data["roles"]}
    expected = {key_for(m, row, d) for row in data["roles"] for d in dims
                for m in ("rubric", "evidence")
                if m == "rubric" or cards[row["id"]][d]["card"] is not None}
    assert records.keys() == expected, (len(records), len(expected))
    predictions = {}
    for outer in range(5):
        train, test = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
        roles = [registry[outer, r["id"]] for r in rows]
        with np.load(root / "assets" / "output" / task / f"encoder_outer_{outer}.npz") as cache:
            encoder = cache["predictions"]
        knn, cos, spread = np.empty_like(gold), np.empty(len(rows)), np.empty_like(gold)
        for inner in range(5):
            held = np.flatnonzero(folds == inner)
            refs = np.flatnonzero((folds != inner) & (folds != outer))
            knn[held], cos[held], spread[held] = neighbor_features(emb, gold, refs, held)
        base, typed = np.empty((*gold.shape, 5)), np.empty((*gold.shape, 5))
        for i, role in enumerate(roles):
            for j, d in enumerate(dims):
                b = records[key_for("rubric", role, d)]
                e = records.get(key_for("evidence", role, d), b)
                base[i, j], typed[i, j] = b["p"], e["p"]
        assert np.allclose(base.sum(-1), 1) and np.allclose(typed.sum(-1), 1)
        candidates = {
            "rubric_isotonic": calibrate(base @ np.arange(1., 6.), gold, train),
            "rubric_fusion_isotonic": cems(base, knn, cos, spread, encoder, gold, train),
            "evidence_fusion_isotonic": cems(typed, knn, cos, spread, encoder, gold, train),
        }
        for method, pred in candidates.items():
            predictions.setdefault(method, np.full_like(gold, np.nan))[test] = np.clip(pred[test], 1, 5)
    assert all(np.isfinite(p).all() for p in predictions.values())

    scale = 1.5 if task == "wang" else 1.
    errors = {m: scale * np.abs(p-gold) for m, p in predictions.items()}
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(20261204)
    draws = [np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
             for _ in range(2000)]
    report = {"model": model_name, "task": task, "n": len(rows), "groups": len(blocks), "dimensions": dims,
              "scale": [1, int(1 + scale * 4)], "score_count": len(records), "bootstrap_draws": len(draws), "methods": {},
              "paired_cems": {}}
    for k, err in errors.items():
        report["methods"][k] = {"mae": float(err.mean()), "rmse": float(np.sqrt((err**2).mean(0)).mean()),
                                 "per_dimension_mae": err.mean(0).tolist()}
        if k == "evidence_fusion_isotonic":
            continue
        delta = errors["evidence_fusion_isotonic"] - err
        boot = np.array([delta[ix].mean(0) for ix in draws])
        report["paired_cems"][k] = {"delta": float(delta.mean()),
                                   "ci95": np.quantile(boot.mean(1), [.025,.975]).tolist(),
                                   "per_dimension_ci95": np.quantile(boot, [.025,.975], axis=0).T.tolist()}
    (model_root / f"{task}_regression.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                       encoding="utf8")
    np.savez_compressed(model_root / f"{task}_heldout_predictions.npz",
                        ids=[r["id"] for r in rows], gold=1+scale*(gold-1),
                        **{m:1+scale*(p-1) for m,p in predictions.items()})
    print(model_name, task, {m: round(v["mae"], 5) for m,v in report["methods"].items()}, flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("tasks", nargs="+", choices=("wang", "cogmed"))
    opts=p.parse_args()
    for task in opts.tasks:
        run(opts.root, opts.model_root, task, opts.model_name)
