"""Score the frozen rubric/evidence inputs with an alternative causal LM."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from score_aes import connect, dump, key_for, messages, read_task
from scorer_reference import DIMENSIONS


def prompt(tokenizer, row, role, dim, evidence, mistral):
    payload = {"text": row["text"], "rubric": DIMENSIONS[dim]["zh"], "dimension": dim,
               "anchors": [{"text": a["text"], "score": a["scores"][dim]} for a in role["anchors"]]}
    if evidence is not None:
        payload["evidence"] = evidence
    chat = messages("预测这一维度的人类均分的最接近档位。仅输出 ASCII 数字 1、2、3、4 或 5。", payload)
    if mistral:
        chat = [{"role": "user", "content": chat[0]["content"] + "\n\n" + chat[1]["content"]}]
    rendered = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    return rendered + (" " if mistral else "")


def infer(model, tokenizer, ids, batch):
    encoded = tokenizer.pad([{"input_ids": row} for _, row in batch],
                            padding=True, return_tensors="pt").to("cuda")
    positions = encoded.attention_mask.long().cumsum(-1).sub(1).clamp(min=0)
    logits = model(**encoded, position_ids=positions, use_cache=False,
                   logits_to_keep=1).logits[:, -1].float()
    selected = logits.index_select(1, ids)
    return selected.softmax(-1).cpu().numpy(), (selected.logsumexp(-1) - logits.logsumexp(-1)).exp().tolist()


def resilient(model, tokenizer, ids, batch):
    try:
        values, mass = infer(model, tokenizer, ids, batch)
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    else:
        for (key, _), row, coverage in zip(batch, values, mass, strict=True):
            if not np.isfinite(row).all() or not np.isfinite(coverage):
                raise ValueError(f"Non-finite score for {key}")
            yield key, dump({"p": row.tolist(), "digit_mass": coverage})
        return
    torch.cuda.empty_cache()
    middle = len(batch) // 2
    yield from resilient(model, tokenizer, ids, batch[:middle])
    yield from resilient(model, tokenizer, ids, batch[middle:])


def score(task, args, model, tokenizer, ids, smoke):
    data_bytes, data, rows = read_task(args.root, task)
    evidence_path = args.root / "assets" / "typed" / f"{task}.json"
    evidence_bytes = evidence_path.read_bytes()
    cards = json.loads(evidence_bytes)
    assert set(cards) == set(rows)
    roles = data["roles"]
    if smoke:
        roles = [r for r in roles if r["outer"] == r["fold"]][:12]
    target = args.output / ("smoke" if smoke else "scores")
    target.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), Path(args.root / "score_aes.py"), args.root / "scorer_reference.py",
               args.model / "manifest.json"]
    fingerprint = hashlib.sha256(data_bytes + evidence_bytes + b"".join(p.read_bytes() for p in sources)).hexdigest()
    with closing(connect(target / f"{task}.sqlite")) as db:
        previous = db.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()
        if previous and previous[0] != fingerprint:
            raise ValueError(f"Checkpoint identity changed for {target}/{task}")
        db.execute("INSERT OR IGNORE INTO meta VALUES ('fingerprint',?)", (fingerprint,))
        db.commit()
        done = {r[0] for r in db.execute("SELECT key FROM records")}
        pending = []
        expected = set()
        for role in roles:
            row = rows[role["id"]]
            for d in data["dimensions"]:
                card = cards[row["id"]][d]["card"]
                for name, evidence in (("rubric", None), ("evidence", card)):
                    if name == "evidence" and card is None:
                        continue
                    key = key_for(name, role, d)
                    expected.add(key)
                    if key not in done:
                        pending.append((key, row, role, d, evidence))
        assert done <= expected
        print(task, "smoke" if smoke else "full", f"{len(done)}/{len(expected)} cached", flush=True)
        count = len(done)
        with torch.inference_mode():
            for start in range(0, len(pending), 512):
                chunk = pending[start:start+512]
                texts = [prompt(tokenizer, row, role, d, evidence, args.mistral)
                         for key, row, role, d, evidence in chunk]
                tokens = tokenizer(texts, add_special_tokens=False)["input_ids"]
                encoded = sorted(zip([item[0] for item in chunk], tokens, strict=True),
                                 key=lambda pair: len(pair[1]))
                i = 0
                while i < len(encoded):
                    n = min(args.batch, max(1, args.token_budget // len(encoded[i][1])))
                    batch = encoded[i:i+n]
                    db.executemany("INSERT INTO records VALUES (?,?)", resilient(model, tokenizer, ids, batch))
                    db.commit()
                    count += len(batch)
                    i += len(batch)
                print(task, "smoke" if smoke else "full", f"{count}/{len(expected)} scored", flush=True)
        assert {r[0] for r in db.execute("SELECT key FROM records")} == expected
        masses = [json.loads(p)["digit_mass"] for p, in db.execute("SELECT payload FROM records")]
        qs = np.quantile(masses, [.05, .5, .95]).tolist()
        print(task, "digit_mass_quantiles", qs, "records", len(masses), flush=True)
        if smoke and qs[1] < .3:
            raise RuntimeError(f"{task}: assistant boundary has low support for digit scores: {qs}")


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--root", type=Path, required=True)
    pa.add_argument("--model", type=Path, required=True)
    pa.add_argument("--output", type=Path, required=True)
    pa.add_argument("--batch", type=int, default=48)
    pa.add_argument("--token-budget", type=int, default=22000)
    pa.add_argument("--mistral", action="store_true")
    pa.add_argument("tasks", nargs="+", choices=("wang", "cogmed"))
    args = pa.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left", local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    vocabulary = tok.get_vocab()
    digits = []
    for digit in "12345":
        encoded = tok.encode(digit, add_special_tokens=False)
        candidate = encoded[0] if len(encoded) == 1 else vocabulary[digit]
        assert tok.decode([candidate]).strip() == digit
        digits.append(candidate)
    assert len(set(digits)) == 5
    mdl = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda"}).eval()
    ids = torch.tensor(digits, device="cuda")
    for task in args.tasks:
        score(task, args, mdl, tok, ids, smoke=True)
    for task in args.tasks:
        score(task, args, mdl, tok, ids, smoke=False)
