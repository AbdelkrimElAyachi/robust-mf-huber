"""MF with and without negative examples, on VALIDATION, without noise.

Usage: python -m scripts.tune_negatives --dataset ml-latest-small

Same grid of settings for every number of negatives (0 = our MF).
Results: results/tuning_negatives_{dataset}.json
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_experiment import bootstrap
from src.config import make_model
from src.data import chronological_split, load_ratings
from src.evaluate import evaluate
from src.models.negative_mf import NegativeMF

RESULTS = Path(__file__).resolve().parents[1] / "results"
NEGATIVES, REGS, SEEDS = (0, 1, 4, 7), (0.01, 0.03, 0.1), (0, 1, 2)
CONFIG = ["negatives", "reg", "epochs"]


def typical_count(model, split, users) -> float:
    """Median number of training ratings of the recommended movies (top 10)."""
    counts = np.bincount(split.train["i"], minlength=split.n_items)
    scores = model.score(users).copy()
    row = pd.Series(np.arange(len(users)), index=users)
    seen = split.train[split.train["u"].isin(users)]
    scores[row[seen["u"]].to_numpy(), seen["i"].to_numpy()] = -np.inf
    return float(np.median(counts[np.argsort(-scores, axis=1)[:, :10]]))


def run(dataset, negatives, reg, seed, epochs):
    split, _ = chronological_split(load_ratings(dataset))
    rows = []

    def check(model, epoch):
        if epoch in epochs:
            res, users = evaluate(model, split, on="val", return_per_user=True)
            rows.append({"negatives": negatives, "reg": reg, "epochs": epoch, "seed": seed,
                         **{m: res[m] for m in ("ndcg@10", "recall@10", "precision@10")},
                         "typical_count": typical_count(model, split, users["u"].to_numpy()),
                         "users": users["ndcg@10"].tolist()})

    NegativeMF(negatives=negatives, reg=reg, lr=0.002, epochs=max(epochs), seed=seed).fit(
        split.train, split.n_users, split.n_items, on_epoch=check)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-1m"])
    ap.add_argument("--epochs", type=int, nargs="+", default=[2, 5, 10, 15, 20, 30])
    ap.add_argument("--jobs", type=int, default=4, help="runs at the same time")
    args = ap.parse_args()

    path = RESULTS / f"tuning_negatives_{args.dataset}.json"
    runs = []
    with ProcessPoolExecutor(args.jobs) as pool:
        grid = itertools.product(NEGATIVES, REGS, SEEDS)
        for job in as_completed([pool.submit(run, args.dataset, *g, args.epochs) for g in grid]):
            runs += job.result()
            path.write_text(json.dumps(runs))

    df = pd.DataFrame(runs)
    mean = df.groupby(CONFIG)[["ndcg@10", "recall@10", "precision@10", "typical_count"]].mean()
    print("NDCG@10 by epochs (mean of 3 seeds)\n", mean["ndcg@10"].unstack("epochs").round(4).to_string())
    best = mean.loc[mean.groupby("negatives")["ndcg@10"].idxmax()]
    print("\nbest settings for each number of negatives\n", best.round(4).to_string())

    split, _ = chronological_split(load_ratings(args.dataset))
    users_of = lambda c: np.mean(df.set_index(CONFIG).loc[c, "users"].tolist(), axis=0)
    scores = {f"negatives={c[0]}": users_of(c) for c in best.index}
    for name in ("popularity-positive", "item_knn"):
        model = make_model(name, args.dataset).fit(split.train, split.n_users, split.n_items)
        _, users = evaluate(model, split, on="val", return_per_user=True)
        scores[name] = users["ndcg@10"].to_numpy()
        print(f"{name}: NDCG@10 {scores[name].mean():.4f}, typical count "
              f"{typical_count(model, split, users['u'].to_numpy()):.0f}")
    print(f"\npaired bootstrap, {len(users)} users")
    for a in list(scores)[1:4]:
        for b in ("negatives=0", "popularity-positive", "item_knn"):
            print(f"{a} - {b}: " + "%.4f [%.4f, %.4f]" % bootstrap(scores[a] - scores[b]))
    print("saved", path)


if __name__ == "__main__":
    main()
