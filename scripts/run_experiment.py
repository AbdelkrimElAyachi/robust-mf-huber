"""Every model x every noise level x 5 seeds x 2 kinds of noise.

Usage: python -m scripts.run_experiment --dataset ml-1m

Settings come from configs/models.yaml and are not changed here. Results go to
validation by default; use --on test only once, for the final numbers.
Every finished run is saved at once, and a restart skips the runs already done:
  results/experiment_{dataset}_{on}.jsonl          one line per run (averages)
  results/experiment_{dataset}_{on}_users.csv      one line per run and user
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread per worker process

import argparse
import itertools
import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from src.config import CONFIG, make_model
from src.data import chronological_split, load_ratings
from src.evaluate import evaluate
from src.noise import KINDS, RATES, SEEDS, noisy_train

RESULTS = Path(__file__).resolve().parents[1] / "results"
MODELS = ("popularity-count", "popularity-positive", "item_knn", "mf", "huber_mf", "adaptive_huber_mf")
MF_MODELS = MODELS[3:]
KEYS = ("model", "kind", "rate", "seed")


def configurations():
    for model, kind, rate, seed in itertools.product(MODELS, KINDS, RATES, SEEDS):
        if rate == 0 and kind != "uniform":
            continue  # no noise: both kinds are the same run
        if rate == 0 and seed > 0 and model not in MF_MODELS:
            continue  # no noise and no random start: every seed is the same run
        yield model, kind, rate, seed


def run(dataset, on, model_name, kind, rate, seed):
    split, _ = chronological_split(load_ratings(dataset))
    train = noisy_train(split.train, dataset, rate, seed, kind=kind)
    model = make_model(model_name, dataset, seed)
    start = time.perf_counter()
    model.fit(train, split.n_users, split.n_items)
    fit_s = time.perf_counter() - start
    result, users = evaluate(model, split, on=on, return_per_user=True)
    users = users[["u", "ndcg@10", "recall@10", "precision@10"]].copy()
    if hasattr(model, "delta_u"):
        users["delta_u"] = model.delta_u[users["u"]]
    else:
        users["delta_u"] = float("nan")
    for name, value in zip(reversed(KEYS), (seed, rate, kind, model_name)):
        users.insert(0, name, value)
    return {"model": model_name, "kind": kind, "rate": rate, "seed": seed, "fit_s": fit_s, **result}, users


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-1m"])
    ap.add_argument("--on", default="val", choices=["val", "test"])
    ap.add_argument("--jobs", type=int, default=4, help="runs at the same time")
    args = ap.parse_args()

    base = RESULTS / f"experiment_{args.dataset}_{args.on}"
    runs_path, users_path = base.with_suffix(".jsonl"), Path(f"{base}_users.csv")
    settings = zlib.crc32(CONFIG.read_bytes())
    done = set()
    if runs_path.exists():
        for line in runs_path.read_text().splitlines():
            old = json.loads(line)
            if old["settings"] != settings:
                raise SystemExit(f"{runs_path.name} was made with other settings: move it away first")
            done.add(tuple(old[k] for k in KEYS))
    todo = [c for c in configurations() if c not in done]
    print(f"{len(done)} runs already done, {len(todo)} to do", flush=True)

    # Draw the noise files first, so that two workers never write the same one.
    train = chronological_split(load_ratings(args.dataset))[0].train
    for kind, seed in itertools.product(KINDS, SEEDS):
        noisy_train(train, args.dataset, 0.0, seed, kind=kind)

    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(run, args.dataset, args.on, *c) for c in todo]
        for n, job in enumerate(as_completed(jobs), 1):
            result, users = job.result()
            users.to_csv(users_path, mode="a", header=not users_path.exists(), index=False)
            with runs_path.open("a") as f:
                f.write(json.dumps({**result, "settings": settings}) + "\n")
            if n % 20 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} runs", flush=True)


if __name__ == "__main__":
    main()
