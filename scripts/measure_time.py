"""Training time of each model, alone on the computer, one thread.

Usage: python -m scripts.measure_time --dataset ml-1m
Results: results/time_{dataset}.csv
"""
from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import time
from pathlib import Path

import pandas as pd

from scripts.run_experiment import MODELS
from src.config import make_model
from src.data import chronological_split, load_ratings

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-1m"])
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    split, _ = chronological_split(load_ratings(args.dataset))
    rows = []
    for repeat in range(args.repeats):  # one round of all models at a time
        for name in MODELS:
            model = make_model(name, args.dataset, repeat)
            start = time.perf_counter()
            model.fit(split.train, split.n_users, split.n_items)
            rows.append({"model": name, "repeat": repeat, "fit_s": time.perf_counter() - start})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"time_{args.dataset}.csv", index=False)
    print(df.groupby("model", sort=False)["fit_s"].agg(["median", "min", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
