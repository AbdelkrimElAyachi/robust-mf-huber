"""Tables from the saved experiment: averages, loss from noise, paired bootstrap, user groups.

Usage: python -m scripts.analyze_experiment --dataset ml-1m

Paired bootstrap: average each user over the seeds, take the difference between
two models for each user, then redraw the users 5000 times. If the 95% interval
contains 0, we cannot say which model is better.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import chronological_split, load_ratings

RESULTS = Path(__file__).resolve().parents[1] / "results"
KEYS = ["model", "kind", "rate", "seed"]
PAIRS = [("huber_mf", "mf"), ("adaptive_huber_mf", "mf"), ("adaptive_huber_mf", "huber_mf")]


def bootstrap(diff: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    low, high = np.percentile(means, [2.5, 97.5])
    return diff.mean(), low, high


def load(dataset: str, on: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = RESULTS / f"experiment_{dataset}_{on}"
    runs = pd.DataFrame(map(json.loads, base.with_suffix(".jsonl").read_text().splitlines()))
    users = pd.read_csv(f"{base}_users.csv").drop_duplicates([*KEYS, "u"], keep="last")
    # The runs without noise are the starting point of both kinds of noise.
    copy = lambda d: pd.concat([d, d[d["rate"] == 0].assign(kind="items")], ignore_index=True)
    return copy(runs), copy(users)


def user_groups(train: pd.DataFrame, users: np.ndarray) -> pd.DataFrame:
    """Three equal groups by how varied the user's CLEAN ratings are, and by profile size."""
    stats = train.groupby("u")["rating"].agg(["std", "size"]).loc[users]
    cut = lambda x, names: pd.qcut(x.rank(method="first"), 3, labels=names).astype(str)
    return pd.DataFrame({"variety": cut(stats["std"], ["1 regular", "2 middle", "3 varied"]),
                         "profile": cut(stats["size"], ["1 short", "2 medium", "3 long"])})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-1m"])
    ap.add_argument("--on", default="val", choices=["val", "test"])
    args = ap.parse_args()
    runs, users = load(args.dataset, args.on)

    for kind in ("uniform", "items"):
        part = runs[runs["kind"] == kind]
        ndcg = part.pivot_table(index="model", columns="rate", values="ndcg@10")
        print(f"\n=== {kind} noise ===\nNDCG@10\n{ndcg.round(4).to_string()}")
        loss = 100 * (1 - ndcg.div(ndcg[0.0], axis=0))
        print(f"loss from noise, in %\n{loss.round(1).to_string()}")
        rmse = part.pivot_table(index="model", columns="rate", values="rmse")
        print(f"RMSE\n{rmse.round(4).to_string()}")

    per_user = users.groupby(["kind", "rate", "model", "u"])["ndcg@10"].mean().unstack("model")
    rows = []
    for (kind, rate), table in per_user.groupby(level=["kind", "rate"]):
        for a, b in PAIRS:
            mean, low, high = bootstrap((table[a] - table[b]).to_numpy())
            rows.append((kind, rate, f"{a} - {b}", mean, low, high, low > 0 or high < 0))
    names = ["kind", "rate", "difference", "mean", "low", "high", "clear"]
    print(f"\n=== paired bootstrap, 95% interval, {per_user.index.get_level_values('u').nunique()} users ===")
    print(pd.DataFrame(rows, columns=names).round(4).to_string(index=False))

    train = chronological_split(load_ratings(args.dataset))[0].train
    groups = user_groups(train, users["u"].unique())
    delta = users[users["model"] == "adaptive_huber_mf"].groupby(["kind", "rate", "u"])["delta_u"].mean()
    for name in groups:
        rows = []
        for (kind, rate), table in per_user.groupby(level=["kind", "rate"]):
            if rate not in (0.0, 0.2) or (rate == 0 and kind == "items"):
                continue
            table = table.droplevel(["kind", "rate"])
            for group, ids in groups.groupby(name).groups.items():
                t = table.loc[ids]
                mean, low, high = bootstrap((t["adaptive_huber_mf"] - t["huber_mf"]).to_numpy())
                rows.append((kind, rate, group, len(ids), delta[kind, rate].loc[ids].median(), t["mf"].mean(),
                             t["huber_mf"].mean(), t["adaptive_huber_mf"].mean(), mean, low, high))
        print(f"\n=== groups by {name}: adaptive - huber ===")
        print(pd.DataFrame(rows, columns=["kind", "rate", "group", "users", "delta_u", "mf", "huber",
                                          "adaptive", "diff", "low", "high"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
