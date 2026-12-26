"""Choose the settings of Item-Based and MF on VALIDATION only (test is not read).

Usage:
    python -m scripts.tune_baselines --dataset ml-1m --model item_knn
    python -m scripts.tune_baselines --dataset ml-1m --model mf --grid wide

Every configuration tried is saved in results/tuning_{model}_{dataset}.json
(with the suffix _wide for the wide grid).
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from src.data import chronological_split, load_ratings, rating_scale
from src.evaluate import evaluate
from src.models.item_knn import ItemKNN
from src.models.mf import MF

RESULTS = Path(__file__).resolve().parents[1] / "results"
KEEP = ("ndcg@10", "recall@10", "precision@10", "rmse", "mae")


def load(dataset):
    split, _ = chronological_split(load_ratings(dataset))
    scale = rating_scale(dataset)
    return split, (min(scale), max(scale))


def item_knn_run(dataset, centered, min_common, shrinkage, rankings=("mean", "sum"), ks=(5, 10, 20)):
    """One similarity matrix, evaluated with every ranking and k."""
    split, scale = load(dataset)
    start = time.perf_counter()
    model = ItemKNN(min_common=min_common, shrinkage=shrinkage, centered=centered,
                    rating_range=scale).fit(split.train, split.n_users, split.n_items)
    fit_s = time.perf_counter() - start
    rows = []
    for ranking, k in itertools.product(rankings, ks):
        model.k, model.ranking = k, ranking  # the similarities do not depend on these
        res = evaluate(model, split, on="val")
        rows.append({"centered": centered, "min_common": min_common, "shrinkage": shrinkage,
                     "ranking": ranking, "k": k, "coverage": model.coverage, "fit_s": fit_s,
                     **{m: res[m] for m in KEEP}})
    return rows


def mf_run(dataset, reg, lr, seed, epochs=40, every=5):
    """One training, evaluated every few epochs."""
    split, scale = load(dataset)
    rows, start = [], time.perf_counter()

    def check(model, epoch):
        if epoch % every == 0:
            res = evaluate(model, split, on="val")
            rows.append({"reg": reg, "lr": lr, "epochs": epoch, "seed": seed,
                         "elapsed_s": time.perf_counter() - start,
                         **{m: res[m] for m in KEEP}})

    MF(reg=reg, lr=lr, epochs=epochs, seed=seed, rating_range=scale).fit(
        split.train, split.n_users, split.n_items, on_epoch=check)
    return rows


def mf_wide_run(dataset, reg, lr, seed):
    """Small learning rates need more epochs: lr * epochs is the same for all."""
    epochs = round(0.016 / lr)
    return mf_run(dataset, reg, lr, seed, epochs=epochs, every=epochs // 8)


# "wide" extends the first grid where its best values were at the edge.
GRIDS = {
    ("item_knn", "first"): (item_knn_run, ((False, True), (2, 5, 10), (0, 10, 30))),
    ("mf", "first"): (mf_run, ((0.01, 0.03, 0.1, 0.3), (0.002, 0.005), (0, 1, 2))),
    ("item_knn", "wide"): (
        item_knn_run, ((False,), (5,), (30, 100, 300, 1000), (("sum",),), ((20, 50, 100, 200),))),
    ("mf", "wide"): (mf_wide_run, ((0.0, 0.003, 0.01), (0.0005, 0.001, 0.002), (0, 1, 2))),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-1m"])
    ap.add_argument("--model", required=True, choices=["item_knn", "mf"])
    ap.add_argument("--grid", default="first", choices=["first", "wide"])
    ap.add_argument("--jobs", type=int, default=4, help="configurations run at the same time")
    args = ap.parse_args()

    suffix = "" if args.grid == "first" else f"_{args.grid}"
    path = RESULTS / f"tuning_{args.model}_{args.dataset}{suffix}.json"
    run, grid = GRIDS[args.model, args.grid]
    runs = []
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(run, args.dataset, *config) for config in itertools.product(*grid)]
        for job in as_completed(jobs):
            runs += job.result()
            path.write_text(json.dumps(runs, indent=1, default=float))

    df = pd.DataFrame(runs)
    if args.model == "mf":  # average the seeds
        df = df.groupby(["reg", "lr", "epochs"], as_index=False).mean().drop(columns="seed")
    print(f"== {args.model} on {args.dataset} (validation), {len(df)} configurations ==")
    print("best by NDCG@10:\n", df.nlargest(5, "ndcg@10").round(4).to_string(index=False))
    print("best by RMSE:\n", df.nsmallest(5, "rmse").round(4).to_string(index=False))
    if args.model == "item_knn":
        print("best NDCG@10 per variant:\n",
              df.groupby(["centered", "ranking"])["ndcg@10"].max().round(4).to_string())
    print("saved", path)


if __name__ == "__main__":
    main()
