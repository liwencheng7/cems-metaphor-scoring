"""Descriptive analyses of frozen outer-fold predictions for the ACL paper."""
import json
from pathlib import Path
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
METHODS = {
    "AutoSCORE": "autoscore_isotonic",
    "RULERS": "rulers_isotonic",
    "Supervised BGE": "bge_isotonic",
    "CEMS": "evidence_fusion_isotonic",
}

def summarize(task):
    rows = json.loads((ROOT / "assets/input" / task / "data.json").read_bytes())["rows"]
    path = ROOT / "evidence_extraction/formal_output" / f"{task}_heldout_predictions.npz"
    with np.load(path) as data:
        assert [r["id"] for r in rows] == data["ids"].tolist()
        gold = data["gold"]
        folds = np.array([r["fold"] for r in rows])
        bands = np.empty(gold.shape, dtype=int)
        for fold in np.unique(folds):
            test = folds == fold
            low, high = np.quantile(gold[~test], [.25, .75], axis=0)
            assert np.all(low < high)
            bands[test] = np.where(gold[test] <= low, 0, np.where(gold[test] >= high, 2, 1))
        reference = np.abs(data[METHODS["CEMS"]] - gold).mean(axis=1)
        results = {}
        for name, method in METHODS.items():
            errors = data[method] - gold
            gain = np.abs(errors).mean(axis=1) - reference
            print(task, name, "CEMS wins", (gain > 1e-9).sum(), "median gain", np.median(gain))
            worst = np.abs(errors).max(axis=1)
            print(task, name, "median maximum error", np.median(worst), "profiles within 0.5", (worst <= .5).sum())
            grouped = []
            for band in range(3):
                by_trait = [errors[:, d][bands[:, d] == band] for d in range(gold.shape[1])]
                grouped.append(np.mean([np.abs(e).mean() for e in by_trait]))
                print(task, name, band, "mean signed error", np.mean([e.mean() for e in by_trait]))
            results[name] = grouped
        return results

if __name__ == "__main__":
    results = [summarize(task) for task in ("cogmed", "wang")]
    rows = []
    for method in METHODS:
        cells = [method]
        for dataset in results:
            for band, value in enumerate(dataset[method]):
                s = f"{value:.3f}"
                if value == min(vals[band] for vals in dataset.values()):
                    s = r"\textbf{" + s + "}"
                cells.append(s)
        rows.append(" & ".join(cells) + r" \\")
    (PAPER / "rating_range_rows.tex").write_text(r"\newcommand{\RangeRows}{%" + "\n" + "\n".join(rows) + "\n}\n", encoding="utf-8")
