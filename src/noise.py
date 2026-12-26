"""Add noise to the TRAINING ratings: replace some of them by another valid rating.

For each seed we draw once, and save to disk:
  rows    the rows to corrupt, in random order (enough for the highest rate)
  values  the wrong rating given to each of these rows
A rate of 5% uses the beginning of this list, 10% a longer part, and so on.
So every model gets exactly the same noisy ratings, and the ratings corrupted
at 5% are also corrupted at 10% and 20%: only the amount of noise changes.

Two kinds of noise, with the same number of corrupted ratings:
  uniform  any training rating can be corrupted
  items    only ratings of some items, drawn at random until they hold 40% of the
           ratings. At a rate of 20%, half of the ratings of these items are wrong.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .data import rating_scale

NOISE_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
RATES = (0.0, 0.05, 0.10, 0.20)
SEEDS = (0, 1, 2, 3, 4)
KINDS = ("uniform", "items")
ITEM_SHARE = 0.4  # share of the ratings held by the items hit by "items" noise


def draw_noise(ratings: np.ndarray, scale: np.ndarray, seed: int, max_rate: float = max(RATES),
               items: np.ndarray | None = None):
    """Uniform noise, or noise on some items only if `items` (item of each rating) is given."""
    rng = np.random.default_rng(seed)
    n = round(max_rate * len(ratings))
    if items is None:
        rows = rng.permutation(len(ratings))[:n]
    else:
        counts = np.bincount(items)
        order = rng.permutation(len(counts))
        n_hit = np.searchsorted(np.cumsum(counts[order]), ITEM_SHARE * len(ratings)) + 1
        rows = rng.permutation(np.flatnonzero(np.isin(items, order[:n_hit])))[:n]
    old = np.searchsorted(scale, ratings[rows])
    if not np.array_equal(scale[old], ratings[rows]):
        raise ValueError("some ratings are not on the scale")
    # Move 1 to n-1 places on the scale (wrapping around): never the same rating,
    # and each of the other ratings has the same chance.
    shift = rng.integers(1, len(scale), size=len(rows))
    return rows, scale[(old + shift) % len(scale)]


def apply_noise(train: pd.DataFrame, rows: np.ndarray, values: np.ndarray, rate: float) -> pd.DataFrame:
    """A noisy copy of train, with a column `corrupted` (for analysis, not for models)."""
    n = round(rate * len(train))
    if n > len(rows):
        raise ValueError(f"rate {rate} is above the highest rate drawn")
    ratings = train["rating"].to_numpy(copy=True)
    corrupted = np.zeros(len(train), dtype=bool)
    ratings[rows[:n]] = values[:n]
    corrupted[rows[:n]] = True
    return train.assign(rating=ratings, corrupted=corrupted)


def noisy_train(train: pd.DataFrame, dataset: str, rate: float, seed: int, folder: Path = NOISE_DIR,
                kind: str = "uniform"):
    """Noisy train for this rate and seed; the draw is saved, then always reused."""
    if kind not in KINDS:
        raise ValueError(kind)
    tag = "" if kind == "uniform" else f"_{kind}"
    path = Path(folder) / f"noise_{dataset}{tag}_seed{seed}.npz"
    fingerprint = zlib.crc32(train[["u", "i", "rating"]].to_numpy(np.float64).tobytes())
    if not path.exists():
        items = train["i"].to_numpy() if kind == "items" else None
        rows, values = draw_noise(train["rating"].to_numpy(), rating_scale(dataset), seed, items=items)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, rows=rows, values=values, fingerprint=fingerprint)
    with np.load(path) as saved:
        if int(saved["fingerprint"]) != fingerprint:
            raise ValueError(f"{path.name} was made for another training set: delete it to redo it")
        return apply_noise(train, saved["rows"], saved["values"], rate)
