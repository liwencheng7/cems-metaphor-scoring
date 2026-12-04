"""Evaluate grouped holdouts and calibration-matched AES regression comparisons."""
import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from fusion_reference import fusion, neighbor_features
from score_aes import METHODS, connect, key_for, read_task


def calibrate(score, gold, train):
    return np.column_stack([
        IsotonicRegression(out_of_bounds="clip").fit(score[train, d], gold[train, d]).predict(score[:, d])
        for d in range(gold.shape[1])
    ])


def rulers_calibration(features, gold, train):
    model = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge(alpha=2.5))
    model.fit(features[train], gold[train])
    latent = model.predict(features)
    for d in range(gold.shape[1]):
        x = np.sort(latent[train, d])
        y = np.sort(gold[train, d])
        latent[:, d] = np.interp(latent[:, d], x + 1e-8 * np.arange(len(x)), y)
    return latent


def read_roles(root, task, data):
    db_path = root / "output" / f"{task}.sqlite"
    if not db_path.is_file():
        raise FileNotFoundError(db_path)
    with closing(connect(db_path)) as db:
        records = {k: json.loads(v) for k, v in db.execute("SELECT key, payload FROM records")}
    dims = data["dimensions"]
    expected = len(data["rows"]) + len(data["roles"]) * len(dims) * len(METHODS)
    if len(records) != expected:
        raise ValueError(f"{task}: expected {expected} records, got {len(records)}")
    return records


def run(root, task):
    _, data, _ = read_task(root, task)
    rows, dims = data["rows"], data["dimensions"]
    gold = np.array([r["gold"] for r in rows], dtype=float)
    folds = np.array([r["fold"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    assert all(np.unique(folds[groups == group]).size == 1 for group in np.unique(groups))
    emb = np.load(root / "assets/input" / task / "frozen.npy").astype(float)
    records = read_roles(root, task, data)
    roles = {(r["outer"], r["id"]): r for r in data["roles"]}
    predictions = {}
    for outer in range(5):
        train, held = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
        selected = [roles[outer, r["id"]] for r in rows]
        with np.load(root / "assets/output" / task / f"encoder_outer_{outer}.npz") as archive:
            encoder = archive["predictions"]
            assert encoder.shape == gold.shape
        knn, cos, spread = np.empty_like(gold), np.empty(len(gold)), np.empty_like(gold)
        for inner in range(5):
            val = np.flatnonzero(folds == inner)
            ref = np.flatnonzero((folds != inner) & (folds != outer))
            knn[val], cos[val], spread[val] = neighbor_features(emb, gold, ref, val)
        neighbor = np.stack([np.broadcast_to(cos[:, None], gold.shape), spread], axis=-1)

        def source(method):
            return [[records[key_for(method, r, dim)] for dim in dims] for r in selected]

        auto = np.array([[a["score"] for a in row] for row in source("autoscore")])
        rulers_records = source("rulers")
        rulers = np.array([[a["score"] for a in row] for row in rulers_records])
        rulers_features = np.array([
            [f for a in row for f in (a["score"], a["confidence"], *a["decisions"],
                                       a["verified"], a["quote_invalid"])]
            for row in rulers_records
        ])
        scores = {
            "bge": encoder, "bge_isotonic": calibrate(encoder, gold, train),
            "autoscore_raw": auto, "autoscore_isotonic": calibrate(auto, gold, train),
            "rulers_raw": rulers, "rulers_isotonic": calibrate(rulers, gold, train),
            "rulers_ridge_quantile": rulers_calibration(rulers_features, gold, train),
        }
        for method in ("rubric", "evidence"):
            p = np.array([[a["p"] for a in row] for row in source(method)])
            assert np.allclose(p.sum(-1), 1)
            q = p @ np.arange(1., 6.)
            entropy = -(p * np.log(np.maximum(p, 1e-30))).sum(-1)
            mods = np.concatenate([neighbor, entropy[..., None]], axis=-1)
            base = np.stack([q, knn, encoder], axis=-1)
            gate = fusion(base, mods, gold, train, True)
            fixed = fusion(base, mods, gold, train, False)
            fixed_no_knn = fusion(base[:, :, [0, 2]], mods, gold, train, False)
            full = gate.copy()
            for d in range(gold.shape[1]):
                others = np.delete(base, d, axis=1).reshape(len(rows), -1)
                z = StandardScaler().fit(others[train]).transform(others)
                model = Ridge(alpha=100).fit(z[train], gold[train, d] - gate[train, d])
                full[:, d] += model.predict(z)
            full = np.clip(full, 1, 5)
            scores.update({
                f"{method}_raw": q, f"{method}_isotonic": calibrate(q, gold, train),
                f"{method}_fusion_raw": full, f"{method}_fusion_isotonic": calibrate(full, gold, train),
                f"{method}_fixed_isotonic": calibrate(fixed, gold, train),
                f"{method}_gate_isotonic": calibrate(gate, gold, train),
                f"{method}_fixed_no_knn_isotonic": calibrate(fixed_no_knn, gold, train),
            })
        for name, values in scores.items():
            predictions.setdefault(name, np.full_like(gold, np.nan))[held] = np.clip(values[held], 1, 5)

    assert all(np.isfinite(p).all() for p in predictions.values())
    scale = 1.5 if task == "wang" else 1.
    errors = {name: scale * np.abs(pred - gold) for name, pred in predictions.items()}
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(20261204)
    draws = [np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
             for _ in range(2000)]
    reference = "evidence_fusion_isotonic"
    pairs = {}
    for name in errors.keys() - {reference}:
        diff = errors[reference] - errors[name]
        draws_mae = np.array([diff[draw].mean(axis=0) for draw in draws])
        pairs[name] = {"delta": float(diff.mean()),
                       "ci95": np.quantile(draws_mae.mean(axis=1), [.025, .975]).tolist(),
                       "per_dimension_delta": diff.mean(axis=0).tolist(),
                       "per_dimension_ci95": np.quantile(draws_mae, [.025, .975], axis=0).T.tolist()}
    report = {
        "task": task, "n": len(rows), "groups": len(blocks), "dimensions": dims,
        "scale": [1, 7 if task == "wang" else 5], "bootstrap_draws": len(draws),
        "methods": {name: {"mae": float(e.mean()), "rmse": float(np.sqrt((e**2).mean(axis=0)).mean()),
                           "per_dimension_mae": e.mean(axis=0).tolist()} for name, e in errors.items()},
        "cems_minus_reference": pairs,
    }
    output = root / "output"
    (output / f"{task}_regression.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")
    np.savez_compressed(output / f"{task}_heldout_predictions.npz", ids=[r["id"] for r in rows],
                        gold=1 + scale * (gold - 1),
                        **{k: 1 + scale * (v - 1) for k, v in predictions.items()})
    print(task, {k: round(v["mae"], 5) for k, v in report["methods"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("task", nargs="+", choices=["wang", "cogmed"])
    args = parser.parse_args()
    for task in args.task:
        run(args.root, task)
