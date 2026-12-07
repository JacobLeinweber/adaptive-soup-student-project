"""Hyperparameter search of the weighted iterative soup: a small joint grid over composition and training HPs.

The composition w (deep_coral, dann, dsan) and the training hyperparameters interact in the iterative soup:
every branch takes its own Adam step from the shared weights before the weighted average, so w scales the
step of each method and overlaps with its learning rate and alignment weight. The composition is therefore
searched together with the hyperparameters instead of being fixed under the DEV hyperparameters first.

Grid (defaults; every factor multiplies the DEV selection of each method, 73 / 33 / 13):
    w                  a few weight points, e.g. uniform, C2 and the point chosen by run_weighted_soup.py
    learning rate      factor 0.5 / 1 / 2 on the learning rate of every method (one global factor)
    alignment weight   factor 0.5 / 1 / 2 on the alignment weight of every method (one global factor)
    source CE weight   fixed at the DEV selection
Factor 1 / 1 is the setting of run_weighted_soup.py, so those soups are part of the grid.

Folder of a combination: <w label>__lr<factor>_al<factor>, e.g. w_2-2-2__lr1_al1.
"""
from __future__ import annotations

import copy
from itertools import product

from uda.composition import UNIFORM_LABEL

DEFAULT_LR_FACTORS = (0.5, 1.0, 2.0)
DEFAULT_ALIGNMENT_FACTORS = (0.5, 1.0, 2.0)
REFERENCE_FACTORS = (1.0, 1.0)  # the DEV hyperparameters unchanged
REFERENCE_LABEL = f"{UNIFORM_LABEL}__lr1_al1"  # uniform soup with the DEV hyperparameters


def factor_text(value: float) -> str:
    """1.0 -> '1', 0.5 -> '0.5', 2.0 -> '2'."""
    return f"{float(value):g}"


def combination_label(weight_label: str, lr_factor: float, alignment_factor: float) -> str:
    return f"{weight_label}__lr{factor_text(lr_factor)}_al{factor_text(alignment_factor)}"


def scaled_hyperparameters(base: dict[str, dict[str, float]], lr_factor: float,
                           alignment_factor: float) -> dict[str, dict[str, float]]:
    """Copy of the per-method hyperparameters with learning rate and alignment weight multiplied."""
    if lr_factor <= 0 or alignment_factor <= 0:
        raise ValueError("Factors must be greater than zero")
    scaled = copy.deepcopy(base)
    for values in scaled.values():
        values["learning_rate"] = float(values["learning_rate"]) * float(lr_factor)
        values["alignment_weight"] = float(values["alignment_weight"]) * float(alignment_factor)
    return scaled


def combinations(weight_points: dict[str, list[float]], base: dict[str, dict[str, float]],
                 lr_factors=DEFAULT_LR_FACTORS, alignment_factors=DEFAULT_ALIGNMENT_FACTORS) -> dict[str, dict]:
    """Every (weight point, lr factor, alignment factor), keyed by folder label."""
    out = {}
    for (label, weights), lr, al in product(weight_points.items(), lr_factors, alignment_factors):
        out[combination_label(label, lr, al)] = {
            "weight_label": label, "weights": [float(w) for w in weights],
            "lr_factor": float(lr), "alignment_factor": float(al),
            "hyperparameters": scaled_hyperparameters(base, lr, al),
        }
    return out
