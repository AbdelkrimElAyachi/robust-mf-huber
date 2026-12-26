"""Ablations on VALIDATION: limits of the per-user delta, and L2 regularization.

Usage: python -m scripts.run_ablations --dataset ml-1m

They show how sensitive the conclusions are. They are NOT used to change
configs/models.yaml. Results: results/ablations_{dataset}.json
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
from src.noise import noisy_train

RESULTS = Path(__file__).resolve().parents[1] / "results"
LOSSES = ("mf", "huber_mf", "adaptive_huber_mf")
LIMITS = {
    "limits 0.1 to 2 (ours)": (0.1, 2.0),
    "no limits": (1e-6, 1e6),
    "narrow, 0.3 to 0.7": (0.3, 0.7),
    "low, 0.1 to 0.3": (0.1, 0.3),
    "high, 0.7 to 2": (0.7, 2.0),
}
REGS = (0.001, 0.01, 0.1)  # 0.01 is ours


def variants():
    for name, (low, high) in LIMITS.items():
        yield "limits", name, "adaptive_huber_mf", {"delta_min": low, "delta_max": high}
    for reg, loss in itertools.product(REGS, LOSSES):
        yield "reg", f"reg {reg}", loss, {"reg": reg}


def run(dataset, study, name, loss, changes, rate, seed):
    split, _ = chronological_split(load_ratings(dataset))
    model = make_model(loss, dataset, seed)
    for key, value in changes.items():
        assert hasattr(model, key)
        setattr(model, key, value)
    model.fit(noisy_train(split.train, dataset, rate, seed), split.n_users, split.n_items)
    res, users = evaluate(model, split, on="val", return_per_user=True)
    return {"study": study, "variant": name, "model": loss, "rate": rate, "seed": seed,
            "ndcg@10": res["ndcg@10"], "rmse": res["rmse"], "users": users["ndcg@10"].tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-1m"])
    ap.add_argument("--rates", type=float, nargs="+", default=[0.0, 0.2])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=5, help="runs at the same time")
    args = ap.parse_args()

    path = RESULTS / f"ablations_{args.dataset}.json"
    grid = [(*v, rate, seed) for v in variants() for rate in args.rates for seed in args.seeds]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for n, job in enumerate(as_completed([pool.submit(run, args.dataset, *g) for g in grid]), 1):
            rows.append(job.result())
            path.write_text(json.dumps(rows))
            if n % 20 == 0 or n == len(grid):
                print(f"{n}/{len(grid)} runs", flush=True)

    df = pd.DataFrame(rows)
    for study in ("limits", "reg"):
        table = df[df["study"] == study].pivot_table(
            index=["variant", "model"], columns="rate", values=["ndcg@10", "rmse"], sort=False)
        print(f"\n=== {study} ===\n{table.round(4).to_string()}")
    users = {k: np.mean(g["users"].tolist(), axis=0) for k, g in df.groupby(["study", "variant", "model", "rate"])}
    print("\npaired bootstrap on NDCG@10, 95% interval")
    a = "adaptive_huber_mf"
    for rate in args.rates:
        for name in list(LIMITS)[1:]:
            d = users["limits", name, a, rate] - users["limits", next(iter(LIMITS)), a, rate]
            print(f"rate {rate}: {name} - ours: " + "%.4f [%.4f, %.4f]" % bootstrap(d))
        for reg in REGS:
            for x, y in (("huber_mf", "mf"), (a, "huber_mf")):
                d = users["reg", f"reg {reg}", x, rate] - users["reg", f"reg {reg}", y, rate]
                print(f"rate {rate}: reg {reg}: {x} - {y}: " + "%.4f [%.4f, %.4f]" % bootstrap(d))
    print("saved", path)


if __name__ == "__main__":
    main()
