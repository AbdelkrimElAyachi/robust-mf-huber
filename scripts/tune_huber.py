"""Try several global deltas for Huber MF on VALIDATION, with and without noise.

Usage: python -m scripts.tune_huber --dataset ml-1m

All other settings are those of `mf` in configs/models.yaml. The squared loss is
included as a reference. For one seed, every delta gets the same noise and the
same random start. Results: results/tuning_huber_{dataset}.json
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from src.config import make_model
from src.data import chronological_split, load_ratings
from src.evaluate import evaluate
from src.models.huber_mf import HuberMF
from src.noise import noisy_train

RESULTS = Path(__file__).resolve().parents[1] / "results"
DELTAS = ("squared", 0.25, 0.5, 1.0, 1.5, 2.0)


def run(dataset, delta, rate, seed):
    split, _ = chronological_split(load_ratings(dataset))
    model = make_model("mf", dataset, seed)
    if delta != "squared":
        model = HuberMF(delta=delta, k=model.k, reg=model.reg, lr=model.lr, epochs=model.epochs,
                        batch_size=model.batch_size, seed=seed, rating_range=model.rating_range)
    model.fit(noisy_train(split.train, dataset, rate, seed), split.n_users, split.n_items)
    res = evaluate(model, split, on="val")
    return {"delta": str(delta), "rate": rate, "seed": seed,
            **{m: res[m] for m in ("ndcg@10", "recall@10", "precision@10", "rmse", "mae")}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-1m"])
    ap.add_argument("--rates", type=float, nargs="+", default=[0.0, 0.2])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=4, help="runs at the same time")
    args = ap.parse_args()

    path = RESULTS / f"tuning_huber_{args.dataset}.json"
    runs = []
    with ProcessPoolExecutor(args.jobs) as pool:
        grid = itertools.product(DELTAS, args.rates, args.seeds)
        for job in as_completed([pool.submit(run, args.dataset, *g) for g in grid]):
            runs.append(job.result())
            path.write_text(json.dumps(runs, indent=1))

    df = pd.DataFrame(runs)
    for metric in ("ndcg@10", "rmse", "mae"):
        table = df.pivot_table(index="delta", columns="rate", values=metric)
        table["mean"] = table.mean(axis=1)
        print(f"\n{metric} (mean of {len(args.seeds)} seeds)\n{table.round(4).to_string()}")
    wide = df.pivot_table(index=["rate", "seed"], columns="delta", values="ndcg@10")
    print("\nNDCG@10 minus squared loss, for each seed\n",
          wide.sub(wide["squared"], axis=0).drop(columns="squared").round(4).to_string())
    print("saved", path)


if __name__ == "__main__":
    main()
