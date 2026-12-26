"""The noise experiment for our three MF models, without and with negative examples.

Usage: python -m scripts.run_negative_experiment --dataset ml-latest-small

Same split, noise files, seeds and settings (k, reg, lr, delta, c) as scripts.run_experiment;
uniform noise only by default (--kinds uniform items for both). All models are graded on validation after 5 epochs (the setting of our models) and
after 10, because negative examples need more training.
Results, saved after each run: results/negative_experiment_{dataset}.jsonl
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_experiment import bootstrap
from src.config import make_model
from src.data import chronological_split, load_ratings
from src.evaluate import evaluate
from src.models.negative_mf import NegativeAdaptiveHuberMF, NegativeHuberMF, NegativeMF
from src.noise import KINDS, RATES, SEEDS, noisy_train

RESULTS = Path(__file__).resolve().parents[1] / "results"
EPOCHS = (5, 10)
LOSSES = {"mf": NegativeMF, "huber_mf": NegativeHuberMF, "adaptive_huber_mf": NegativeAdaptiveHuberMF}
NEGATIVES = (0, 4)


def run(dataset, loss, negatives, kind, rate, seed):
    split, _ = chronological_split(load_ratings(dataset))
    train = noisy_train(split.train, dataset, rate, seed, kind=kind)
    ours = make_model(loss, dataset, seed)
    rows = []

    def check(model, epoch):
        if epoch in EPOCHS:
            res, users = evaluate(model, split, on="val", return_per_user=True)
            rows.append({"model": loss, "negatives": negatives, "epochs": epoch, "kind": kind, "rate": rate, "seed": seed,
                         **{m: res[m] for m in res if "@" in m}, "users": users["ndcg@10"].tolist()})

    settings = {k: getattr(ours, k) for k in ("k", "reg", "lr", "batch_size", "seed", "rating_range",
                                              "delta", "c", "delta_min", "delta_max", "n_min", "warmup")
                if hasattr(ours, k)}
    LOSSES[loss](negatives=negatives, epochs=max(EPOCHS), **settings).fit(
        train, split.n_users, split.n_items, on_epoch=check)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-1m"])
    ap.add_argument("--jobs", type=int, default=5, help="runs at the same time")
    ap.add_argument("--kinds", nargs="+", default=["uniform"], choices=KINDS)
    args = ap.parse_args()

    path = RESULTS / f"negative_experiment_{args.dataset}.jsonl"
    path.unlink(missing_ok=True)
    grid = [(loss, n, kind, rate, seed) for kind in args.kinds for rate in RATES for n in NEGATIVES
            for loss in LOSSES for seed in SEEDS]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for done, job in enumerate(as_completed([pool.submit(run, args.dataset, *g) for g in grid]), 1):
            rows += job.result()
            with path.open("a") as f:
                f.writelines(json.dumps(r) + "\n" for r in job.result())
            if done % 20 == 0:
                print(f"{done}/{len(grid)} runs", flush=True)

    df = pd.DataFrame(rows)
    for kind in args.kinds:
        table = df[df["kind"] == kind].pivot_table(index=["epochs", "negatives", "model"], columns="rate", values="ndcg@10")
        print(f"\n{kind} noise, NDCG@10\n{table.round(4).to_string()}")
        print(f"loss from noise, in %\n{(100 * (1 - table.div(table[0.0], axis=0))).round(1).to_string()}")
    print("\npaired bootstrap, 95% interval")
    for (epochs, kind, rate), part in df.groupby(["epochs", "kind", "rate"]):
        users = {m: np.mean(g["users"].tolist(), axis=0) for m, g in part.groupby(["model", "negatives"])}
        pairs = [((m, 4), (m, 0)) for m in LOSSES]
        pairs += [(("huber_mf", 4), ("mf", 4)), (("adaptive_huber_mf", 4), ("huber_mf", 4))]
        for a, b in pairs:
            print(epochs, kind, rate, a, "-", b, "%.4f [%.4f, %.4f]" % bootstrap(users[a] - users[b]))
    print("saved", path)


if __name__ == "__main__":
    main()
