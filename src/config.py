"""Build the models with the settings saved in configs/models.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml

from .data import rating_scale
from .models.adaptive_huber_mf import AdaptiveHuberMF
from .models.huber_mf import HuberMF
from .models.item_knn import ItemKNN
from .models.mf import MF
from .models.popularity import Popularity

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "models.yaml"


def make_model(name: str, dataset: str, seed: int = 0):
    """`seed` is the random start of the MF models; the other models have no randomness."""
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))[name]
    if name.startswith("popularity"):
        return Popularity(**settings)
    scale = rating_scale(dataset)
    limits = (float(scale.min()), float(scale.max()))
    if name == "item_knn":
        return ItemKNN(**settings, rating_range=limits)
    kind = {"mf": MF, "huber_mf": HuberMF, "adaptive_huber_mf": AdaptiveHuberMF}[name]
    return kind(**settings, seed=seed, rating_range=limits)
