"""Train each model once per noise level and save what the Streamlit app shows.

Usage: python -m scripts.save_demo        (ML-1M, seed 0, about 3 minutes)

The settings are the fixed ones of configs/models.yaml. Nothing is chosen here.
Each saved top 10 is checked against the per-user NDCG@10 of the final test run.
Result: data/processed/demo_ml-1m.npz (not in Git, it contains MovieLens ratings).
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

from scripts.run_experiment import MODELS
from src.config import make_model
from src.data import RAW_DIR, chronological_split, load_ratings
from src.metrics import precision_recall_ndcg_at_k
from src.noise import KINDS, RATES, noisy_train

ROOT = Path(__file__).resolve().parents[1]
DATASET, SEED, K = "ml-1m", 0, 10


def relevant_items(split) -> dict:
    liked = split.test[split.test["rating"] >= 4]
    return {int(u): set(g) for u, g in liked.groupby("u")["i"]}


def top_movies(model_name: str, kind: str, rate: float) -> np.ndarray:
    split, _ = chronological_split(load_ratings(DATASET))
    model = make_model(model_name, DATASET, SEED)
    model.fit(noisy_train(split.train, DATASET, rate, SEED, kind=kind), split.n_users, split.n_items)
    relevant = relevant_items(split)
    users = np.array(sorted(relevant))
    scores = np.asarray(model.score(users), dtype=np.float64).copy()
    seen = pd.concat([split.train, split.val])
    seen = seen[seen["u"].isin(users)]
    scores[np.searchsorted(users, seen["u"]), seen["i"]] = -np.inf
    # same way of breaking ties as src/evaluate.py, for a longest list of 20
    top = np.argpartition(-scores, 20, axis=1)[:, :20]
    order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1, kind="stable")
    return np.take_along_axis(top, order, axis=1)[:, :K]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=5, help="runs at the same time")
    args = ap.parse_args()

    split, _ = chronological_split(load_ratings(DATASET))
    relevant = relevant_items(split)
    users = np.array(sorted(relevant))
    grid = [(m, k, r) for m, k, r in itertools.product(MODELS, KINDS, RATES) if r > 0 or k == "uniform"]
    with ProcessPoolExecutor(args.jobs) as pool:
        tops = list(pool.map(top_movies, *zip(*grid)))

    saved = pd.read_csv(ROOT / "results" / f"experiment_{DATASET}_test_users.csv")
    saved = saved[saved["seed"] == SEED].set_index(["model", "kind", "rate", "u"])["ndcg@10"].sort_index()
    worst = 0.0
    for (m, k, r), top in zip(grid, tops):
        ndcg = [precision_recall_ndcg_at_k(row, relevant[u], K)[2] for u, row in zip(users.tolist(), top)]
        worst = max(worst, np.abs(saved.loc[(m, k, r)].loc[users].to_numpy() - ndcg).max())
    print(f"{len(grid)} lists x {len(users)} users; largest NDCG@10 gap with the test run: {worst:.1e}")
    if worst > 1e-9:
        raise SystemExit("the lists do not match the final test run: nothing saved")

    movies = pd.read_csv(RAW_DIR / DATASET / "movies.dat", sep="::", engine="python", encoding="latin-1",
                         names=["item", "title", "genres"]).set_index("item").loc[split.item_ids]
    train = split.train[split.train["u"].isin(users)]
    liked = split.test[split.test["rating"] >= 4]
    path = ROOT / "data" / "processed" / f"demo_{DATASET}.npz"
    np.savez_compressed(
        path, keys=np.array(["|".join(map(str, g)) for g in grid]), tops=np.array(tops, dtype=np.int16),
        users=users, user_ids=split.user_ids[users],
        titles=movies["title"].to_numpy(dtype=str), genres=movies["genres"].to_numpy(dtype=str),
        train=train[["u", "i", "rating"]].to_numpy(np.int16), liked=liked[["u", "i"]].to_numpy(np.int16))
    print(f"saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
