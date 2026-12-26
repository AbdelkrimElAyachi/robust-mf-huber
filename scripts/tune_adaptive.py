"""Try several values of c for adaptive Huber MF on VALIDATION, with and without noise.

Usage: python -m scripts.tune_adaptive --dataset ml-1m
(run scripts.tune_huber first: its squared and global-delta runs, made with the
same seeds and the same noise, are the reference)

c gets as many tries as the global delta did. Besides the scores we save how the
delta_u behave, and how much weight corrupted and clean ratings keep:
weight = min(1, delta_u / |error|). Results: results/tuning_adaptive_{dataset}.json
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

from src.config import make_model
from src.data import chronological_split, load_ratings
from src.evaluate import evaluate
from src.models.adaptive_huber_mf import AdaptiveHuberMF
from src.noise import noisy_train

RESULTS = Path(__file__).resolve().parents[1] / "results"
CS = (0.3, 0.45, 0.6, 0.9, 1.345)


def run(dataset, c, rate, seed):
    split, _ = chronological_split(load_ratings(dataset))
    h = make_model("huber_mf", dataset, seed)
    model = AdaptiveHuberMF(c=c, delta=h.delta, k=h.k, reg=h.reg, lr=h.lr, epochs=h.epochs,
                            batch_size=h.batch_size, seed=seed, rating_range=h.rating_range)
    train = noisy_train(split.train, dataset, rate, seed)
    model.fit(train, split.n_users, split.n_items)
    res = evaluate(model, split, on="val")

    u, i = train["u"].to_numpy(), train["i"].to_numpy()
    e = train["rating"].to_numpy() - (
        model.mu + model.bu[u] + model.bi[i] + np.einsum("ij,ij->i", model.P[u], model.Q[i]))
    weight = np.minimum(1, model.delta_u[u] / np.maximum(np.abs(e), 1e-12))
    bad = train["corrupted"].to_numpy()
    d10, d50, d90 = np.percentile(model.delta_u, [10, 50, 90])
    return {"c": c, "rate": rate, "seed": seed,
            **{m: res[m] for m in ("ndcg@10", "recall@10", "precision@10", "rmse", "mae")},
            "delta_p10": d10, "delta_median": d50, "delta_p90": d90,
            "weight_clean": weight[~bad].mean(),
            "weight_corrupted": weight[bad].mean() if bad.any() else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-1m"])
    ap.add_argument("--rates", type=float, nargs="+", default=[0.0, 0.2])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=4, help="runs at the same time")
    args = ap.parse_args()

    ref = pd.DataFrame(json.loads((RESULTS / f"tuning_huber_{args.dataset}.json").read_text()))
    ref["model"] = "delta=" + ref["delta"]
    path = RESULTS / f"tuning_adaptive_{args.dataset}.json"
    runs = []
    with ProcessPoolExecutor(args.jobs) as pool:
        grid = itertools.product(CS, args.rates, args.seeds)
        for job in as_completed([pool.submit(run, args.dataset, *g) for g in grid]):
            runs.append(job.result())
            path.write_text(json.dumps(runs, indent=1, default=float))

    df = pd.DataFrame(runs)
    df["model"] = "adaptive c=" + df["c"].astype(str)
    both = pd.concat([ref[ref["rate"].isin(args.rates) & ref["seed"].isin(args.seeds)], df])
    for metric in ("ndcg@10", "rmse", "mae"):
        table = both.pivot_table(index="model", columns="rate", values=metric)
        table["mean"] = table.mean(axis=1)
        print(f"\n{metric} (mean of {len(args.seeds)} seeds)\n{table.round(4).to_string()}")
    wide = both.pivot_table(index=["rate", "seed"], columns="model", values="ndcg@10")
    best = f"delta={make_model('huber_mf', args.dataset).delta}"
    diff = wide.filter(like="adaptive").sub(wide[best], axis=0)
    print(f"\nNDCG@10 minus Huber {best}, for each seed\n{diff.round(4).to_string()}")
    print("\ndelta_u and weights\n", df.groupby(["c", "rate"])[
        ["delta_p10", "delta_median", "delta_p90", "weight_clean", "weight_corrupted"]
    ].mean().round(3).to_string())
    print("saved", path)


if __name__ == "__main__":
    main()
