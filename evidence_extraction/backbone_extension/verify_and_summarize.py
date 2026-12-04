"""Verify the two backbone runs and summarize paired regression MAE."""
import json
from pathlib import Path
import sqlite3
from contextlib import closing

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent.parent / "assets" / "input"
RESULTS = HERE / "results"
MODELS = {"llama31_8b": "Llama-3.1-8B-Instruct", "mistral_7b": "Mistral-7B-Instruct-v0.3"}
METHODS = ("rubric_isotonic", "rubric_fusion_isotonic", "evidence_fusion_isotonic")


def verify(key, model_name, task):
    local = RESULTS / key
    raw = json.loads((REFERENCE / task / "data.json").read_bytes())
    cards = json.loads((HERE / "assets" / "typed" / f"{task}.json").read_bytes())
    report = json.loads((local / f"{task}_regression.json").read_bytes())
    dims, rows = raw["dimensions"], raw["rows"]
    group = np.array([r["group"] for r in rows])
    folds = np.array([r["fold"] for r in rows])
    blocks = [np.flatnonzero(group == g) for g in np.unique(group)]
    assert all(len(set(folds[i])) == 1 for i in blocks)
    assert (report["model"], report["task"], report["n"], report["groups"], report["dimensions"]) == (
        model_name, task, len(rows), len(blocks), dims)
    assert report["bootstrap_draws"] == 2000
    keys = {f"{m}/{r['outer']}/{r['id']}/{d}" for r in raw["roles"] for d in dims
            for m in ("rubric", "evidence") if m == "rubric" or cards[r["id"]][d]["card"] is not None}
    db_path = local / "scores" / f"{task}.sqlite"
    with closing(sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert keys == {k for k, in db.execute("select key from records")}
        assert report["score_count"] == len(keys)
    scale = 1.5 if task == "wang" else 1.
    rng = np.random.default_rng(20261204)
    draws = [np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
             for _ in range(2000)]
    with np.load(local / f"{task}_heldout_predictions.npz") as npz:
        assert npz["ids"].tolist() == [r["id"] for r in rows]
        y = 1+scale*(np.array([r["gold"] for r in rows])-1)
        np.testing.assert_array_equal(y,npz["gold"])
        e = {}
        for m in METHODS:
            pred = npz[m]
            assert pred.shape == y.shape and np.isfinite(pred).all()
            assert (pred >= 1).all() and (pred <= 1+scale*4).all()
            e[m] = np.abs(pred-y)
            rec = report["methods"][m]
            np.testing.assert_allclose([rec["mae"],rec["rmse"]],
                                       [e[m].mean(),np.sqrt((e[m]**2).mean(0)).mean()],atol=1e-12,rtol=0)
            np.testing.assert_allclose(rec["per_dimension_mae"],e[m].mean(0),atol=1e-12,rtol=0)
        for m in METHODS[:2]:
            d = e[METHODS[2]] - e[m]
            b = np.array([d[ix].mean(0) for ix in draws])
            rec = report["paired_cems"][m]
            np.testing.assert_allclose(rec["delta"],d.mean(),atol=1e-12,rtol=0)
            np.testing.assert_allclose(rec["ci95"],np.quantile(b.mean(1),[.025,.975]),atol=1e-12,rtol=0)
            np.testing.assert_allclose(rec["per_dimension_ci95"],np.quantile(b,[.025,.975],axis=0).T,
                                       atol=1e-12,rtol=0)
    print(key, task, "verified", len(keys), "scores")
    return report


if __name__ == "__main__":
    rows = []
    for task in ("cogmed", "wang"):
        r=json.loads((HERE.parent/"formal_output"/f"{task}_regression.json").read_bytes())
        vals=[r["methods"][m]["mae"] for m in METHODS]
        delta=r["cems_minus_reference"][METHODS[1]]
        lo,hi=delta["ci95"]
        rows.append(f"| Qwen3-14B-AWQ | {task.upper()} | "+" | ".join(f"{v:.4f}" for v in vals)
                    +f" | {delta['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    for key,name in MODELS.items():
        assert (RESULTS/key/"exit.txt").read_text().strip() == "0"
        for task in ("cogmed","wang"):
            r=verify(key,name,task)
            vals=[r["methods"][m]["mae"] for m in METHODS]
            delta=r["paired_cems"][METHODS[1]]
            lo,hi=delta["ci95"]
            rows.append(f"| {name} | {task.upper()} | "+" | ".join(f"{v:.4f}" for v in vals)
                        +f" | {delta['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    header=[
        "# 类型化证据 CEMS 跨评分底座结果", "",
        "两个底座使用 BF16。证据卡冻结并来自已完成的 Qwen3-14B-AWQ 抽取。各底座用同一分组、锚例和训练侧校准协议。差值为完整 CEMS 减去无证据融合。", "",
        "| 底座 | 数据集 | 量规单路 MAE | 无证据融合 MAE | 完整 CEMS MAE | 证据差值及 95% 区间 |",
        "|---|---|---:|---:|---:|---|",
    ]
    (RESULTS/"RESULTS.md").write_text("\n".join(header+rows+[""]),encoding="utf8")
