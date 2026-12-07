"""Composition of the weighted iterative soup: weight grid (C3), label-free score per method (C2), label-free selection.

Order of every weight vector: (deep_coral, dann, dsan). The weights only enter the averaging step of the
iterative soup (run_iterative_soup.weighted_average_state_dicts); nothing else of the training changes.

C3  The composition is a parameter of the search: a grid on the simplex in steps of 1/6 without zero
    shares, i.e. every permutation of (4, 1, 1)/6, (3, 2, 1)/6 and (2, 2, 2)/6 = 3 + 6 + 1 = 10 points.
    (2, 2, 2)/6 is the uniform soup, the reference.
C2  The composition is fixed beforehand from a label-free score of each finished single-method model on
    target train (SHOT's information maximization, Liang et al. 2020):
        score = H(mean prediction) - mean H(prediction)
    The first term is high when the predictions spread over the classes, the second is low when every window
    is predicted confidently; a collapsed model (all windows one class) gets a score near 0. By Jensen's
    inequality the score is never negative. Per (transfer, seed) the three scores are normalized to weights
    (w_m = s_m / sum s), and the median over all (transfer, seed) pairs, normalized again, is the C2 weight.

Selection of a grid point uses no target labels: per transfer the seed mean of a label-free criterion ranks
the weight points, and the mean reciprocal rank over the transfers (as the MRR of the evaluation) picks the
most stable point. Target labels are only read in make_weighted_soup_tables.py for the report.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import permutations

import numpy as np

METHODS = ("deep_coral", "dann", "dsan")
GRID_STEPS = 6
# Shares in sixths of the three patterns without zeros; their permutations give the 10 grid points.
GRID_PATTERNS = ((4, 1, 1), (3, 2, 1), (2, 2, 2))
UNIFORM_LABEL = "w_2-2-2"
# Label-free criteria a soup run stores and whether lower values are better.
SELECTION_CRITERIA = {"dev_risk": True, "src_ce": True, "im_score": False}


def weight_grid() -> list[tuple[int, int, int]]:
    """The 10 grid points as sixths, uniform first, then (4,1,1) and (3,2,1) permutations in sorted order."""
    points = {(2, 2, 2)}
    for pattern in GRID_PATTERNS:
        points.update(permutations(pattern))
    return [(2, 2, 2)] + sorted(points - {(2, 2, 2)}, reverse=True)


def sixths_to_weights(sixths: tuple[int, int, int]) -> list[float]:
    total = sum(sixths)
    return [share / total for share in sixths]


def weight_label(weights) -> str:
    """Folder name of a weight point: w_4-1-1 for grid points, w_c2_0.412-0.301-0.287 otherwise."""
    fractions = [Fraction(float(w)).limit_denominator(GRID_STEPS) for w in weights]
    if all(abs(float(f) - float(w)) < 1e-9 for f, w in zip(fractions, weights)) and sum(fractions) == 1:
        return "w_" + "-".join(str(int(f * GRID_STEPS)) for f in fractions)
    return "w_c2_" + "-".join(f"{float(w):.3f}" for w in weights)


def entropy(probabilities: np.ndarray) -> np.ndarray:
    """Shannon entropy (natural log) along the last axis; 0 * log 0 counts as 0."""
    p = np.asarray(probabilities, dtype=np.float64)
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=-1)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def information_maximization(logits: np.ndarray) -> dict:
    """SHOT score of one model on unlabelled windows: H(mean p) - mean H(p), with both terms."""
    p = softmax(logits)
    mean_entropy = float(entropy(p).mean())
    diversity = float(entropy(p.mean(axis=0)))
    return {"im_score": diversity - mean_entropy, "mean_entropy": mean_entropy, "entropy_of_mean": diversity}


def normalize_scores(scores: list[float]) -> list[float]:
    """w_m = s_m / sum(s); uniform if every score is 0 (all three models collapsed)."""
    s = np.clip(np.asarray(scores, dtype=np.float64), 0.0, None)
    if s.sum() <= 0:
        return [1 / len(s)] * len(s)
    return [float(w) for w in s / s.sum()]


def aggregate_weights(per_run_weights: list[list[float]]) -> list[float]:
    """One weight vector for all transfers: median of every share over the (transfer, seed) pairs, normalized."""
    if not per_run_weights:
        raise ValueError("No per-run weights to aggregate")
    median = np.median(np.asarray(per_run_weights, dtype=np.float64), axis=0)
    return [float(w) for w in median / median.sum()]


def reciprocal_ranks(values: dict[str, float], lower_is_better: bool) -> dict[str, float]:
    """1 / rank of every key; best = rank 1, ties share the best rank, NaN ranks last."""
    def key(value):
        if not np.isfinite(value):
            return np.inf
        return value if lower_is_better else -value
    ordered = {name: key(value) for name, value in values.items()}
    return {name: 1.0 / (1 + sum(other < own for other in ordered.values())) for name, own in ordered.items()}


def select_most_stable(criterion_by_transfer: dict[str, dict[str, float]], lower_is_better: bool) -> tuple[str, dict]:
    """Pick the weight point with the highest mean reciprocal rank over the transfers.

    criterion_by_transfer: transfer -> weight label -> seed mean of the label-free criterion.
    Ties go to the higher worst-case reciprocal rank, then to the uniform point, then by label.
    Returns the chosen label and, per label, the MRR and the worst reciprocal rank.
    """
    labels = sorted({label for values in criterion_by_transfer.values() for label in values})
    per_transfer = [reciprocal_ranks(values, lower_is_better) for values in criterion_by_transfer.values()]
    summary = {}
    for label in labels:
        ranks = [rr[label] for rr in per_transfer if label in rr]
        if len(ranks) != len(per_transfer):
            continue  # a point without a value for every transfer is not ranked
        summary[label] = {"mrr": float(np.mean(ranks)), "worst_reciprocal_rank": float(np.min(ranks))}
    if not summary:
        raise ValueError("No weight point has a criterion value for every transfer")
    chosen = max(summary, key=lambda label: (summary[label]["mrr"], summary[label]["worst_reciprocal_rank"],
                                             label == UNIFORM_LABEL, label))
    return chosen, summary
