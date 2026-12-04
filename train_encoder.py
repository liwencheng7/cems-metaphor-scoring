"""Fold-isolated BGE multitask regression for inner OOF and outer evaluation."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

EPOCHS = (2, 5, 10)


def fit(model_path, features, gold, train, held, epochs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    backbone = AutoModel.from_pretrained(model_path, local_files_only=True).cuda()
    head = nn.Sequential(nn.LayerNorm(backbone.config.hidden_size),
                         nn.Linear(backbone.config.hidden_size, gold.shape[1])).cuda()
    with torch.no_grad():
        nn.init.normal_(head[1].weight, std=0.01)
        head[1].bias.copy_(gold[train].mean(0))
    optimizer = torch.optim.AdamW([
        {"params": backbone.parameters(), "lr": 2e-5},
        {"params": head.parameters(), "lr": 0.002, "weight_decay": 0},
    ], weight_decay=0.01, fused=True)
    result = {}
    for epoch in range(1, max(epochs) + 1):
        backbone.train()
        head.train()
        for indices in torch.as_tensor(rng.permutation(train), device="cuda").split(16):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                hidden = backbone(**{k: v[indices] for k, v in features.items()}).last_hidden_state
                output = head(hidden[:, 0]).float()
                loss = nn.functional.smooth_l1_loss(output, gold[indices], beta=0.3)
            loss.backward()
            nn.utils.clip_grad_norm_(itertools.chain(backbone.parameters(), head.parameters()), 1.0)
            optimizer.step()
        if epoch in epochs:
            backbone.eval()
            head.eval()
            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                chunks = []
                for indices in torch.as_tensor(held, device="cuda").split(64):
                    hidden = backbone(**{k: v[indices] for k, v in features.items()}).last_hidden_state
                    chunks.append(head(hidden[:, 0]).float().cpu().numpy())
            result[epoch] = np.clip(np.concatenate(chunks), 1, 5)
    return result


def save(path, **arrays):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["cogmed", "wang"])
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    task = args.task
    rows = json.loads(Path(f"input/{task}/data.json").read_bytes())["rows"]
    folds = np.array([row["fold"] for row in rows])
    gold = torch.tensor([row["gold"] for row in rows], device="cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    features = tokenizer([row["text"] for row in rows], return_tensors="pt",
                         padding=True, truncation=True, max_length=128).to("cuda")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    out = Path("output") / task
    out.mkdir(parents=True, exist_ok=True)
    for a, b in itertools.combinations(range(5), 2):
        path = out / f"encoder_pair_{a}_{b}.npz"
        if not path.exists():
            mask = (folds == a) | (folds == b)
            results = fit(args.model, features, gold, np.flatnonzero(~mask), np.flatnonzero(mask),
                          EPOCHS, 20261126 + a * 10 + b)
            save(path, **{str(k): v for k, v in results.items()})
        print(task, "encoder pair", a, b, flush=True)
    targets = gold.cpu().numpy()
    for outer in range(5):
        path = out / f"encoder_outer_{outer}.npz"
        if not path.exists():
            train, held = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
            oof = {epoch: np.empty_like(targets) for epoch in EPOCHS}
            for inner in range(5):
                if inner == outer:
                    continue
                a, b = sorted([outer, inner])
                mask = (folds == a) | (folds == b)
                with np.load(out / f"encoder_pair_{a}_{b}.npz") as pair:
                    for epoch in EPOCHS:
                        oof[epoch][folds == inner] = pair[str(epoch)][folds[mask] == inner]
            errors = [np.abs(oof[e][train] - targets[train]).mean() for e in EPOCHS]
            epoch = EPOCHS[int(np.argmin(errors))]
            final = fit(args.model, features, gold, train, held, (epoch,), 20261226 + outer)
            predictions = oof[epoch]
            predictions[held] = final[epoch]
            save(path, predictions=predictions, epoch=epoch, inner_mae=errors)
        print(task, "encoder outer", outer, flush=True)


if __name__ == "__main__":
    main()
