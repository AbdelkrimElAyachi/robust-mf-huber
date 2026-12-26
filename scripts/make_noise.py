"""Draw and save the noise of every seed, and print what it changes.

Usage: python -m scripts.make_noise --dataset ml-1m
"""
from __future__ import annotations

import argparse

from src.data import chronological_split, load_ratings
from src.noise import RATES, SEEDS, noisy_train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-1m"])
    args = ap.parse_args()
    train = chronological_split(load_ratings(args.dataset))[0].train
    print(f"== {args.dataset}: {len(train)} training ratings, mean {train['rating'].mean():.3f} ==")
    for seed in SEEDS:
        for rate in RATES:
            noisy = noisy_train(train, args.dataset, rate, seed)
            changed = noisy["rating"] != train["rating"]
            assert (changed == noisy["corrupted"]).all()
            size = (noisy["rating"] - train["rating"])[changed].abs().mean() if rate else 0.0
            print(f"seed {seed}  rate {rate:4.0%}  changed {changed.sum():6d} ({changed.mean():.2%})  "
                  f"average change {size:.2f} stars  new mean {noisy['rating'].mean():.3f}")


if __name__ == "__main__":
    main()
