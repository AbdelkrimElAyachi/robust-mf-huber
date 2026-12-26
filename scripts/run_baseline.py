"""End-to-end baseline run: split the data, fit Popularity, evaluate.

Usage:
    python -m scripts.run_baseline --dataset ml-latest-small
    python -m scripts.run_baseline --dataset ml-1m
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import chronological_split, load_ratings
from src.evaluate import evaluate
from src.models.popularity import Popularity

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-1m"])
    args = ap.parse_args()

    split, info = chronological_split(load_ratings(args.dataset), val_frac=0.1, test_frac=0.1)
    print(f"== {args.dataset} ==")
    print(split.summary().to_string(index=False))
    print("filter of unknown users/items:", info)

    out = {"dataset": args.dataset, "split_info": info, "results": {}}
    for mode in ("count", "positive"):
        model = Popularity(mode=mode).fit(split.train, split.n_users, split.n_items)
        for on in ("val", "test"):
            res = evaluate(model, split, on=on)
            out["results"][f"popularity-{mode}/{on}"] = res
            print(f"Popularity[{mode}] on {on}: "
                  f"users={res['n_users_ranked']}  NDCG@10={res['ndcg@10']:.4f}  "
                  f"Recall@10={res['recall@10']:.4f}  Precision@10={res['precision@10']:.4f}")

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"popularity_{args.dataset}.json"
    path.write_text(json.dumps(out, indent=2, default=int))
    print("saved", path)


if __name__ == "__main__":
    main()
