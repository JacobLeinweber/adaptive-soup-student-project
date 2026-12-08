"""Optional evaluation after every training epoch, for the epoch curves (how many epochs are needed).

Off by default: evaluate() returns {} and training and logs are exactly as before. run_hp_soup_experiment.py
--epoch-eval switches it on per transfer with activate(); every training loop (Deep CORAL, DANN, DSAN, epoch
and mini-batch soup) then adds these columns to its train_log.csv row of the epoch:
    eval_target_test_weighted_f1, eval_target_test_macro_f1, eval_target_test_accuracy   (target labels)
    eval_src_ce        mean cross-entropy on source val (label-free w.r.t. the target)
    eval_im_score      SHOT information maximization on target train (no labels)
The target-test labels are only written to the log for the plot; nothing in training or selection reads them.

The model is evaluated in eval mode without gradients (as uda.evaluation.predict) and put back into the mode
it was in, so the training steps are the same as without the evaluation. No random numbers are drawn.
"""
from __future__ import annotations

import numpy as np

_STATE: dict | None = None


def activate(transfer, device) -> None:
    """Load the evaluation data of one transfer; evaluate() is active until deactivate()."""
    global _STATE
    from .data import load_label_map, load_labeled, load_unlabeled
    from .evaluation import true_labels
    source_x, source_y, _ = load_labeled(transfer.family, transfer.source)
    target_x = load_unlabeled(transfer.family, transfer.target)
    labels = true_labels(transfer)
    _STATE = {"device": device, "source_val": (source_x["val"], source_y["val"]),
              "target_train": target_x["train"], "target_test": (target_x["test"], labels["target_test"]),
              "num_classes": len(load_label_map(transfer))}


def deactivate() -> None:
    global _STATE
    _STATE = None


def active() -> bool:
    return _STATE is not None


def evaluate(model) -> dict:
    """Columns for the epoch row; {} when not active."""
    if _STATE is None:
        return {}
    from .composition import information_maximization
    from .criteria import features_and_logits, per_window_ce
    from .evaluation import compute_metrics
    was_training = model.training
    device = _STATE["device"]
    x_val, y_val = _STATE["source_val"]
    x_test, y_test = _STATE["target_test"]
    _, logits_val = features_and_logits(model, x_val, device)
    _, logits_train = features_and_logits(model, _STATE["target_train"], device)
    _, logits_test = features_and_logits(model, x_test, device)
    model.train(was_training)
    metrics = compute_metrics(y_test, logits_test.argmax(1), _STATE["num_classes"])
    return {
        "eval_target_test_weighted_f1": metrics["weighted_f1"],
        "eval_target_test_macro_f1": metrics["macro_f1"],
        "eval_target_test_accuracy": metrics["accuracy"],
        "eval_src_ce": float(per_window_ce(logits_val, y_val).mean()),
        "eval_im_score": information_maximization(logits_train)["im_score"],
    }
