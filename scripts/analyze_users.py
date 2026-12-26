"""Who gains and who loses with Huber? Does it hurt rare but real tastes?

Usage: python -m scripts.analyze_users --dataset ml-1m   (validation)

1. Differences between users, from the saved experiment (no training).
2. Unusual ratings: a CLEAN validation rating is unusual if it is at least 1.5
   stars away from the movie's clean training mean. We compare the error of the
   three losses on usual and unusual ratings, and on rarely rated movies.
3. Users with unusual tastes: thirds by the average distance between their clean
   training ratings and the movie means.
Results: results/unusual_ratings_{dataset}.csv
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_experiment import PAIRS, bootstrap, load
from src.config import make_model
from src.data import chronological_split, load_ratings
from src.noise import noisy_train

RESULTS = Path(__file__).resolve().parents[1] / "results"
LOSSES = ("mf", "huber_mf", "adaptive_huber_mf")


def run(dataset, loss, rate, seed):
    split, _ = chronological_split(load_ratings(dataset))
    model = make_model(loss, dataset, seed)
    model.fit(noisy_train(split.train, dataset, rate, seed), split.n_users, split.n_items)
    by_item = split.train.groupby("i")["rating"].agg(["mean", "size"])
    val = split.val
    far = (val["rating"] - by_item["mean"].loc[val["i"]].to_numpy()).abs() >= 1.5
    rare = by_item["size"].loc[val["i"]].to_numpy() < 100
    e2 = (val["rating"] - model.predict(val["u"].to_numpy(), val["i"].to_numpy())) ** 2
    groups = {"all": far | True, "usual": ~far, "unusual": far, "movies < 100 ratings": rare}
    return [{"model": loss, "rate": rate, "seed": seed, "ratings": name, "n": int(np.sum(g)),
             "rmse": float(np.sqrt(e2[g].mean()))} for name, g in groups.items()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-1m"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--jobs", type=int, default=5, help="runs at the same time")
    args = ap.parse_args()

    _, users = load(args.dataset, "val")
    per_user = users.groupby(["kind", "rate", "model", "u"])["ndcg@10"].mean().unstack("model")
    print("=== share of users for whom the first model is better / equal / worse (NDCG@10) ===")
    for rate, (a, b) in itertools.product((0.0, 0.2), PAIRS):
        t = per_user.loc[("uniform", rate)]
        d = t[a] - t[b]
        print(f"rate {rate}: {a} vs {b}: {(d > 1e-9).mean():.0%} / {(d.abs() <= 1e-9).mean():.0%} / "
              f"{(d < -1e-9).mean():.0%}   10% lowest {d.quantile(.1):.4f}, median {d.median():.4f}, "
              f"10% highest {d.quantile(.9):.4f}")

    train = chronological_split(load_ratings(args.dataset))[0].train
    distance = (train["rating"] - train.groupby("i")["rating"].transform("mean")).abs().groupby(train["u"]).mean()
    ids = per_user.loc[("uniform", 0.0)].index
    third = pd.qcut(distance.loc[ids].rank(method="first"), 3, labels=["1 usual", "2 middle", "3 unusual"])
    print("\n=== users by how unusual their tastes are: NDCG@10 and difference, 95% interval ===")
    for rate, group in itertools.product((0.0, 0.2), third.cat.categories):
        t = per_user.loc[("uniform", rate)].loc[third.index[third == group]]
        line = "  ".join(f"{m} {t[m].mean():.4f}" for m in LOSSES)
        diffs = "  ".join(f"{a}-{b} " + "%.4f [%.4f, %.4f]" % bootstrap((t[a] - t[b]).to_numpy()) for a, b in PAIRS)
        print(f"rate {rate} {group} (n={len(t)}): {line}\n     {diffs}")

    grid = list(itertools.product([args.dataset], LOSSES, (0.0, 0.2), args.seeds))
    with ProcessPoolExecutor(args.jobs) as pool:
        df = pd.DataFrame(sum(pool.map(run, *zip(*grid)), []))
    df.to_csv(RESULTS / f"unusual_ratings_{args.dataset}.csv", index=False)
    print("\n=== RMSE on clean validation ratings ===")
    print(df.pivot_table(index=["ratings", "n"], columns=["rate", "model"], values="rmse", sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
