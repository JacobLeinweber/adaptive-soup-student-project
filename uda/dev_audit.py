"""DEV audit (T12): AdaTime's domain classifier for several seeds at once, weight diagnostics and DEV variants.

uda.criteria keeps DEV as ported from AdaTime (dev_weights, dev_value); it stays the old variant and is not changed.
This module adds what the audit needs:

    dev_weights_seeds    the domain classifiers of uda.criteria.dev_weights for several seeds in one go: the same
                         split, the same random draws in the same order (initialisation, then the 30 permutations of
                         each learning rate), the same SGD steps; only the matrix products are batched over the
                         3 learning rates x seeds. Returns, per seed, the weights of the validation windows and the
                         diagnostics of the classifier (hold-out accuracy of every learning rate, AUC, weights of the
                         held-out source-train windows).
    dev_value_guarded    DEV with eta = 0 when all weights are equal (Var(W) = 0, or equal up to rounding), else
                         exactly uda.criteria.dev_value. AdaTime's get_dev_value (utils.py:149-162) and the official
                         code (dev.py, get_dev_risk) divide 0 by 0 there.
    zero_one_errors      0-1 error per window, the loss named in the docstring of get_dev_value (utils.py:153).
    weight_summary       mean, maximum and effective sample size of a set of weights.

Paper: You, Wang, Long, Jordan, "Towards Accurate Model Selection in Deep Unsupervised Domain Adaptation", ICML 2019
(Algorithm 1, Eq. 7-10).
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .criteria import (DEV_EPOCHS, DEV_LEARNING_RATES, DEV_TRAIN_SIZE, SKORCH_BATCH_SIZE, SKORCH_VALID_FOLDS, DomainMLP,
                       dev_value, predict_proba)

CONSTANT_WEIGHTS = 1e-9  # relative range (max - min) / max of the weights below which they count as equal


def _train_group(x: torch.Tensor, y: torch.Tensor, inits: list[dict], perms: torch.Tensor,
                 lrs: torch.Tensor) -> list[dict]:
    """SGD as uda.criteria.fit_domain_classifier for M classifiers with the same number of training windows.

    x: (M, n, d) training windows of each classifier, y: (M, n), inits: initial state of each DomainMLP,
    perms: (M, epochs, n) the permutation of every epoch, lrs: (M,). Returns the trained state of each classifier.
    """
    eps = torch.finfo(torch.float32).eps
    w0 = torch.stack([s["dense0.weight"] for s in inits]).requires_grad_()
    b0 = torch.stack([s["dense0.bias"] for s in inits]).requires_grad_()
    w1 = torch.stack([s["output.weight"] for s in inits]).requires_grad_()
    b1 = torch.stack([s["output.bias"] for s in inits]).requires_grad_()
    params = [w0, b0, w1, b1]
    rate = [lrs.view(-1, 1, 1), lrs.view(-1, 1), lrs.view(-1, 1, 1), lrs.view(-1, 1)]
    rows = torch.arange(x.shape[0]).unsqueeze(1)
    n = x.shape[1]
    for epoch in range(perms.shape[1]):
        order = perms[:, epoch]
        for start in range(0, n, SKORCH_BATCH_SIZE):
            index = order[:, start:start + SKORCH_BATCH_SIZE]
            xb, yb = x[rows, index], y[rows, index]
            hidden = torch.relu(torch.baddbmm(b0.unsqueeze(1), xb, w0.transpose(1, 2)))
            probs = torch.softmax(torch.baddbmm(b1.unsqueeze(1), hidden, w1.transpose(1, 2)), dim=-1)
            nll = -torch.log(probs + eps).gather(2, yb.unsqueeze(2)).squeeze(2)
            grads = torch.autograd.grad(nll.mean(dim=1).sum(), params)  # each classifier: gradient of its own mean
            with torch.no_grad():
                for p, g, r in zip(params, grads, rate):
                    p.sub_(r * g)
    return [{"dense0.weight": w0[m].detach().clone(), "dense0.bias": b0[m].detach().clone(),
             "output.weight": w1[m].detach().clone(), "output.bias": b1[m].detach().clone()} for m in range(x.shape[0])]


def dev_weights_seeds(source_features: np.ndarray, target_features: np.ndarray, validation_features: np.ndarray,
                      seeds: tuple[int, ...]) -> dict[int, dict]:
    """Importance weights of the validation windows and classifier diagnostics, per seed of the domain classifier.

    For one seed the result is that of uda.criteria.dev_weights(..., seed) up to floating-point rounding of the
    batched products (checked in make_dev_audit.py). Label 1 = source train, 0 = target train;
    weight = P(target | x) / P(source | x) * N_source / N_target (AdaTime utils.py:224, paper Algorithm 1).
    """
    n_source, n_target = len(source_features), len(target_features)
    dim = source_features.shape[1]
    x = np.concatenate([source_features, target_features])
    y = np.concatenate([np.ones(n_source, dtype=np.int64), np.zeros(n_target, dtype=np.int64)])
    models, tests = [], {}
    for seed in seeds:
        x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=DEV_TRAIN_SIZE, random_state=seed)
        tests[seed] = (x_test, y_test)
        train_index, _ = next(StratifiedKFold(SKORCH_VALID_FOLDS).split(x_train, y_train))
        xs = torch.as_tensor(x_train[train_index], dtype=torch.float32)
        ys = torch.as_tensor(y_train[train_index], dtype=torch.long)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for lr in DEV_LEARNING_RATES:  # the draws of fit_domain_classifier, in its order
                init = {k: v.detach().clone() for k, v in DomainMLP(dim).state_dict().items()}
                perms = torch.stack([torch.randperm(len(xs)) for _ in range(DEV_EPOCHS)])
                models.append({"seed": seed, "lr": lr, "x": xs, "y": ys, "init": init, "perms": perms})
    for n in sorted({len(m["x"]) for m in models}):  # batch the classifiers with the same number of windows
        group = [m for m in models if len(m["x"]) == n]
        states = _train_group(torch.stack([m["x"] for m in group]), torch.stack([m["y"] for m in group]),
                              [m["init"] for m in group], torch.stack([m["perms"] for m in group]),
                              torch.tensor([m["lr"] for m in group], dtype=torch.float32))
        for m, state in zip(group, states):
            classifier = DomainMLP(dim)
            classifier.load_state_dict(state)
            m["classifier"] = classifier.eval()
    out = {}
    for seed in seeds:
        x_test, y_test = tests[seed]
        own = [m for m in models if m["seed"] == seed]
        probs_test = [predict_proba(m["classifier"], x_test) for m in own]
        accuracies = [float((p.argmax(1) == y_test).mean()) for p in probs_test]
        best = accuracies.index(max(accuracies))
        chosen = own[best]["classifier"]
        p_val = predict_proba(chosen, validation_features)
        p_test = probs_test[best]
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = p_val[:, 0] / p_val[:, 1] * n_source / n_target
            held_out_source = p_test[y_test == 1, 0] / p_test[y_test == 1, 1] * n_source / n_target
        try:
            auc = float(roc_auc_score(y_test, p_test[:, 1]))
        except ValueError:
            auc = float("nan")
        out[seed] = {"weights": weights, "dev_lr": DEV_LEARNING_RATES[best], "domain_accuracy": accuracies[best],
                     "domain_accuracies": accuracies, "domain_auc": auc, "held_out_source_weights": held_out_source,
                     "n_fit": len(own[best]["x"])}
    return out


def zero_one_errors(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """1.0 where the predicted class is wrong, else 0.0 (float64)."""
    return (np.asarray(logits).argmax(1) != np.asarray(labels)).astype(np.float64)


def weights_constant(weights: np.ndarray) -> bool:
    weights = np.asarray(weights, dtype=np.float64)
    top = float(np.max(np.abs(weights)))
    return top == 0.0 or float(np.ptp(weights)) <= CONSTANT_WEIGHTS * top


def dev_value_guarded(weights: np.ndarray, errors: np.ndarray) -> tuple[float, float]:
    """DEV and eta; eta = 0 when all weights are equal, otherwise exactly uda.criteria.dev_value.

    With equal weights Cov(L, W) = Var(W) = 0, so every eta gives the same variance (paper Eq. 3-4) and the control
    variate cannot help; eta = 0 gives DEV = mean(L), the importance-weighted risk. AdaTime divides 0 by 0 there
    (NaN), or, when the weights differ only by rounding, a rounding error by a rounding error.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(weights).all():
        return float("nan"), float("nan")
    if weights_constant(weights):
        return float(np.mean(weights * np.asarray(errors, dtype=np.float64))), 0.0
    return dev_value(weights, errors)


def weight_summary(weights: np.ndarray) -> dict:
    """Mean, maximum, effective sample size (sum w)^2 / sum w^2 and its share of the windows."""
    weights = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(weights).all() or len(weights) == 0:
        return {"mean": float("nan"), "max": float("nan"), "ess": float("nan"), "ess_share": float("nan")}
    ess = float(weights.sum() ** 2 / np.sum(weights ** 2)) if np.any(weights) else 0.0
    return {"mean": float(weights.mean()), "max": float(weights.max()), "ess": ess, "ess_share": ess / len(weights)}
