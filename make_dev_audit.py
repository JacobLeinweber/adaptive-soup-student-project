"""T12: DEV audit, stage 1 (no training). Is DEV usable as a label-free criterion on our splits?

Steps, run in this order:

    python make_dev_audit.py compute       # DEV diagnostics of every run and every seed of the domain classifier
    python make_dev_audit.py validate      # batched classifiers against the sequential uda.criteria (30 runs)
    python make_dev_audit.py calibration   # additional probe: a calibrated domain classifier (T7 runs, seed 52)
    python make_dev_audit.py analyse       # selections, stability, rank correlations, the four usability criteria

compute: for the 192 runs of the alignment-weight sensitivity (T7, paper convention, seed 52, 12 transfers) and the
1800 runs of the hyperparameter search (T10, 100 combinations, 6 cross-dataset transfers), the eval-mode features
of source train, target train and source val are computed from the checkpoint, and the domain classifier of DEV
(AdaTime, uda.criteria) is trained for the five seeds 52, 100, 445, 545, 881 (uda.dev_audit.dev_weights_seeds).
Per run and seed: accuracy and AUC of the classifier on its hold-out, mean, maximum and effective sample size of
the weights on source val, the weights of the held-out source-train windows (calibration where the classifier's
assumption holds), and DEV in three variants:
    dev_ce_adatime    AdaTime / uda.criteria.dev_value: cross-entropy per window (the old variant)
    dev_ce_guarded    as dev_ce_adatime, but eta = 0 when all weights are equal (uda.dev_audit.dev_value_guarded)
    dev_01_guarded    0-1 error per window instead of the cross-entropy, eta guarded the same way
No target labels are read in this step. Rows are appended to results/tables/T12_dev_runs.csv as they are done, so
an interrupted run continues where it stopped.

analyse: reads T12_dev_runs.csv and, for the evaluation only, target-val labels through the stored scores
(T7_metrics_all_splits.csv; criteria.csv of the search). Target test is not read. The four criteria for "DEV is
usable" were fixed before the analysis (T12 task): mean weight in [0.5, 2] in at least 80 % of the runs; DEV never
negative; the same choice for at least 4 of the 5 classifier seeds; mean Spearman correlation with the oracle on
target val at least as high as that of SRC (evaluation only, never selection).

Tables in results/tables/: T12_dev_runs.csv, T12_dev_validation.csv, T12_dev_calibration_probe.csv,
T12_dev_summary.csv, T12_dev_selection.csv, T12_dev_stability.csv, T12_dev_rank_correlation.csv,
T12_dev_usability.csv.

Example: python make_dev_audit.py compute --device mps
"""
from __future__ import annotations

import argparse
import csv
import math
import time

import numpy as np
import pandas as pd
import torch

from src.training.train_transfer import ROOT
from uda.criteria import dev_value, features_and_logits, per_window_ce
from uda.data import check_output_dir, get_transfer, load_labeled, load_source_only_model, load_unlabeled
from uda.dev_audit import dev_value_guarded, dev_weights_seeds, weight_summary, weights_constant, zero_one_errors
from uda.hp_search import combinations, load_config

TABLES = ROOT / "results" / "tables"
RUNS_TABLE = TABLES / "T12_dev_runs.csv"
SEARCH = ROOT / "results" / "hp_search" / "cross_dataset_seed52"
SEARCH_CONFIG = ROOT / "configs" / "hp_search_cross_dataset.json"
DEV_SEEDS = (52, 100, 445, 545, 881)  # the five seeds of the project
COLUMNS = ["study", "family", "transfer", "method", "variant", "combination", "factor", "learning_rate",
           "source_ce_weight", "alignment_weight", "n_source_train", "n_target_train", "n_source_val", "seed",
           "dev_lr", "domain_accuracy", "domain_accuracy_lr0.1", "domain_accuracy_lr0.05", "domain_accuracy_lr0.01",
           "domain_auc", "n_fit", "weights_finite", "weights_constant", "w_mean", "w_max", "w_ess", "w_ess_share",
           "w_held_out_source_mean", "w_held_out_source_ess_share", "src_ce", "src_error",
           "dev_ce_adatime", "eta_ce_adatime", "dev_ce_guarded", "eta_ce_guarded", "dev_01_guarded", "eta_01_guarded",
           "iwcv_ce", "iwcv_01", "stored_dev_risk", "stored_dev_weight_mean", "stored_dev_lr"]


# ---------------------------------------------------------------- runs

def t7_runs() -> list[dict]:
    """The 192 paper-convention runs of the alignment-weight sensitivity (seed 52)."""
    from make_sensitivity_tables import all_runs  # T7 run list (paper convention and AdaTime weights)
    from src.training.experiments import TRANSFERS
    runs = []
    for transfer in TRANSFERS:
        for run in all_runs():
            if run.convention != "paper":
                continue
            runs.append({"study": "T7", "family": transfer.family, "transfer": transfer.name, "method": run.method,
                         "variant": run.variant, "combination": "", "factor": run.factor, "learning_rate": 3e-4,
                         "source_ce_weight": run.source_weight, "alignment_weight": run.alignment_weight,
                         "checkpoint": run.folder(transfer) / "model_last.pt", "stored": None})
    return runs


def t10_runs() -> list[dict]:
    """The 1800 runs of the hyperparameter search, with the DEV values stored by the search (classifier seed 52)."""
    config = load_config(SEARCH_CONFIG)
    stored = pd.read_csv(SEARCH / "criteria.csv").set_index(["combination", "method", "transfer"])
    runs = []
    for name in config["transfers"]:
        transfer = get_transfer(name)
        for method in config["methods"]:
            for c in combinations(config, method):
                folder = SEARCH / "runs" / f"c{c.id:03d}" / method / name
                row = stored.loc[(c.id, method, name)]
                runs.append({"study": "T10", "family": transfer.family, "transfer": name, "method": method,
                             "variant": f"c{c.id:03d}", "combination": c.id, "factor": "", "learning_rate": c.learning_rate,
                             "source_ce_weight": c.source_ce_weight, "alignment_weight": c.alignment_weight,
                             "checkpoint": folder / "model_last.pt",
                             "stored": {"stored_dev_risk": row["dev_risk"], "stored_dev_weight_mean": row["dev_weight_mean"],
                                        "stored_dev_lr": row["dev_lr"]}})
    return runs


def run_key(row: dict) -> tuple:
    return row["study"], row["transfer"], row["method"], str(row["variant"])


# ---------------------------------------------------------------- compute

def diagnose(run: dict, data: dict, device: torch.device) -> list[dict]:
    """All seeds of the domain classifier for one run; no target labels."""
    transfer = get_transfer(run["transfer"])
    source_x, source_y, target_x = data["source_x"], data["source_y"], data["target_x"]
    model = load_source_only_model(transfer, run["checkpoint"]).to(device)
    source_features, _ = features_and_logits(model, source_x["train"], device)
    target_features, _ = features_and_logits(model, target_x["train"], device)
    val_features, val_logits = features_and_logits(model, source_x["val"], device)
    ce = per_window_ce(val_logits, source_y["val"])
    error = zero_one_errors(val_logits, source_y["val"])
    per_seed = dev_weights_seeds(source_features, target_features, val_features, DEV_SEEDS)
    rows = []
    for seed in DEV_SEEDS:
        result = per_seed[seed]
        weights = result["weights"]
        finite = bool(np.isfinite(weights).all())
        summary = weight_summary(weights)
        held_out = weight_summary(result["held_out_source_weights"])
        with np.errstate(divide="ignore", invalid="ignore"):
            old, old_eta = dev_value(weights, ce) if finite else (math.nan, math.nan)
        new_ce, new_ce_eta = dev_value_guarded(weights, ce)
        new_01, new_01_eta = dev_value_guarded(weights, error)
        row = {key: run[key] for key in ("study", "family", "transfer", "method", "variant", "combination", "factor",
                                          "learning_rate", "source_ce_weight", "alignment_weight")}
        row.update({"n_source_train": len(source_features), "n_target_train": len(target_features),
                    "n_source_val": len(val_features), "seed": seed, "dev_lr": result["dev_lr"],
                    "domain_accuracy": result["domain_accuracy"],
                    **{f"domain_accuracy_lr{lr:g}": acc for lr, acc in zip((0.1, 0.05, 0.01), result["domain_accuracies"])},
                    "domain_auc": result["domain_auc"], "n_fit": result["n_fit"], "weights_finite": finite,
                    "weights_constant": finite and weights_constant(weights), "w_mean": summary["mean"],
                    "w_max": summary["max"], "w_ess": summary["ess"], "w_ess_share": summary["ess_share"],
                    "w_held_out_source_mean": held_out["mean"], "w_held_out_source_ess_share": held_out["ess_share"],
                    "src_ce": float(ce.mean()), "src_error": float(error.mean()),
                    "dev_ce_adatime": old, "eta_ce_adatime": old_eta, "dev_ce_guarded": new_ce, "eta_ce_guarded": new_ce_eta,
                    "dev_01_guarded": new_01, "eta_01_guarded": new_01_eta,
                    "iwcv_ce": float(np.mean(weights * ce)) if finite else math.nan,
                    "iwcv_01": float(np.mean(weights * error)) if finite else math.nan})
        stored = run["stored"] if seed == 52 and run["stored"] else {}
        row.update({key: stored.get(key, "") for key in ("stored_dev_risk", "stored_dev_weight_mean", "stored_dev_lr")})
        rows.append(row)
    return rows


def compute(device: torch.device, studies: list[str]) -> None:
    check_output_dir(TABLES)
    done = set()
    if RUNS_TABLE.is_file():
        existing = pd.read_csv(RUNS_TABLE, dtype=str, keep_default_na=False)
        counts = existing.groupby(["study", "transfer", "method", "variant"]).size()
        done = {key for key, n in counts.items() if n == len(DEV_SEEDS)}
        if len(done) * len(DEV_SEEDS) != len(existing):  # an interrupted row block: drop it and redo the run
            keep = [tuple(r) in done for r in existing[["study", "transfer", "method", "variant"]].to_numpy()]
            existing[keep].to_csv(RUNS_TABLE, index=False)
    else:
        with RUNS_TABLE.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=COLUMNS).writeheader()
    runs = [run for study in studies for run in (t7_runs() if study == "T7" else t10_runs())]
    todo = [run for run in runs if run_key(run) not in done]
    print(f"{len(runs)} runs, {len(runs) - len(todo)} done before, {len(todo)} to do; seeds {DEV_SEEDS}; device {device}",
          flush=True)
    tic, finished = time.perf_counter(), 0
    data, data_key = None, None
    for run in todo:
        transfer = get_transfer(run["transfer"])
        if data_key != transfer.name:
            source_x, source_y, _ = load_labeled(transfer.family, transfer.source)  # source labels only
            data = {"source_x": source_x, "source_y": source_y,
                    "target_x": load_unlabeled(transfer.family, transfer.target)}  # target windows, no labels
            data_key = transfer.name
        rows = diagnose(run, data, device)
        with RUNS_TABLE.open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=COLUMNS).writerows(rows)
        finished += 1
        if finished % 25 == 0 or finished == len(todo):
            rate = (time.perf_counter() - tic) / finished
            print(f"{finished}/{len(todo)} runs, {rate:.1f} s per run, about {rate * (len(todo) - finished) / 60:.0f} min left "
                  f"(last: {run['study']} {run['variant']} {run['method']} {run['transfer']})", flush=True)
    table = pd.read_csv(RUNS_TABLE)
    order = {"T7": 0, "T10": 1}
    table = table.sort_values(["study", "transfer", "method", "variant", "seed"],
                              key=lambda s: s.map(order) if s.name == "study" else s, kind="stable")
    table.to_csv(RUNS_TABLE, index=False, float_format="%.10g")
    print(f"Saved: {RUNS_TABLE.relative_to(ROOT)} ({len(table)} rows)", flush=True)


# ---------------------------------------------------------------- validate

VALIDATION_RUNS = 30
VALIDATION_TABLE = TABLES / "T12_dev_validation.csv"


def validate(device: torch.device) -> None:
    """Batched classifiers (T12_dev_runs.csv) against the sequential uda.criteria.dev_weights, for a sample of runs.

    The two compute the same SGD steps from the same random draws; they differ only in the rounding of the batched
    matrix products. The table shows how far DEV moves under that rounding alone.
    """
    from uda.criteria import dev_weights
    table = pd.read_csv(RUNS_TABLE)
    table["variant"] = table["variant"].astype(str)
    runs = t7_runs() + t10_runs()
    rng = np.random.default_rng(52)
    sample = [runs[i] for i in sorted(rng.choice(len(runs), size=VALIDATION_RUNS, replace=False))]
    rows = []
    for run in sample:
        transfer = get_transfer(run["transfer"])
        source_x, source_y, _ = load_labeled(transfer.family, transfer.source)
        target_x = load_unlabeled(transfer.family, transfer.target)
        model = load_source_only_model(transfer, run["checkpoint"]).to(device)
        source_features, _ = features_and_logits(model, source_x["train"], device)
        target_features, _ = features_and_logits(model, target_x["train"], device)
        val_features, val_logits = features_and_logits(model, source_x["val"], device)
        ce = per_window_ce(val_logits, source_y["val"])
        batched = table[(table["study"] == run["study"]) & (table["transfer"] == run["transfer"])
                        & (table["method"] == run["method"]) & (table["variant"] == str(run["variant"]))].set_index("seed")
        for seed in DEV_SEEDS:
            weights, details = dev_weights(source_features, target_features, val_features, seed)
            with np.errstate(divide="ignore", invalid="ignore"):
                risk, _ = dev_value(weights, ce) if np.isfinite(weights).all() else (math.nan, math.nan)
            b = batched.loc[seed]
            rows.append({"study": run["study"], "transfer": run["transfer"], "method": run["method"],
                         "variant": run["variant"], "seed": seed, "lr_sequential": details["dev_lr"], "lr_batched": b["dev_lr"],
                         "accuracy_sequential": details["dev_domain_accuracy"], "accuracy_batched": b["domain_accuracy"],
                         "w_mean_sequential": float(np.mean(weights)), "w_mean_batched": b["w_mean"],
                         "dev_ce_adatime_sequential": risk, "dev_ce_adatime_batched": b["dev_ce_adatime"],
                         "weights_constant": bool(b["weights_constant"])})
        print(f"validated: {run['study']} {run['variant']} {run['method']} {run['transfer']}", flush=True)
    out = pd.DataFrame(rows)
    out["w_mean_relative_difference"] = (out["w_mean_batched"] - out["w_mean_sequential"]).abs() / out["w_mean_sequential"].abs()
    out["dev_relative_difference"] = ((out["dev_ce_adatime_batched"] - out["dev_ce_adatime_sequential"]).abs()
                                      / out["dev_ce_adatime_sequential"].abs().clip(lower=1.0))
    out.to_csv(VALIDATION_TABLE, index=False, float_format="%.10g")
    print(f"Saved: {VALIDATION_TABLE.relative_to(ROOT)}")


# ---------------------------------------------------------------- calibration probe

CALIBRATION_TABLE = TABLES / "T12_dev_calibration_probe.csv"
CALIBRATION_CS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def calibration_probe(device: torch.device) -> None:
    """Additional probe for the stage-2 question, on the 192 runs of T7 with seed 52 only.

    AdaTime's classifier is chosen by accuracy and is not calibrated. Here a logistic regression on standardised
    features, with its L2 strength chosen by 3-fold cross-validated log-loss (so its probabilities are calibrated),
    estimates the same density ratio on the same 80/20 split. Its weights on the held-out source-train windows show
    whether the weights degenerate because of the classifier (then their mean moves to 1 and their effective sample
    size grows) or because source and target hardly overlap (then the effective sample size stays small). The held-out
    source-train windows come from the same distribution as the classifier's source class, the situation a hold-out
    from source train (stage 2) would create for the validation windows.
    """
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.metrics import log_loss, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows, data, data_key = [], None, None
    for run in t7_runs():
        transfer = get_transfer(run["transfer"])
        if data_key != transfer.name:
            source_x, source_y, _ = load_labeled(transfer.family, transfer.source)
            data = (source_x, source_y, load_unlabeled(transfer.family, transfer.target))
            data_key = transfer.name
        source_x, source_y, target_x = data
        model = load_source_only_model(transfer, run["checkpoint"]).to(device)
        source_features, _ = features_and_logits(model, source_x["train"], device)
        target_features, _ = features_and_logits(model, target_x["train"], device)
        val_features, val_logits = features_and_logits(model, source_x["val"], device)
        n_source, n_target = len(source_features), len(target_features)
        x = np.concatenate([source_features, target_features]).astype(np.float64)
        y = np.concatenate([np.ones(n_source, dtype=np.int64), np.zeros(n_target, dtype=np.int64)])
        x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8, random_state=52)
        classifier = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=list(CALIBRATION_CS), cv=3, scoring="neg_log_loss",
                                                                          max_iter=3000))
        classifier.fit(x_train, y_train)
        p_test = classifier.predict_proba(x_test)  # columns: label 0 (target), label 1 (source)
        p_val = classifier.predict_proba(val_features.astype(np.float64))
        held_out = p_test[y_test == 1, 0] / p_test[y_test == 1, 1] * n_source / n_target
        weights = p_val[:, 0] / p_val[:, 1] * n_source / n_target
        ce = per_window_ce(val_logits, source_y["val"])
        risk, _ = dev_value_guarded(weights, ce)
        h, v = weight_summary(held_out), weight_summary(weights)
        rows.append({"study": "T7", "transfer": run["transfer"], "method": run["method"], "variant": run["variant"],
                     "classifier": "logistic regression, L2 by 3-fold log-loss", "C": float(classifier[-1].C_[0]),
                     "domain_auc": float(roc_auc_score(y_test, p_test[:, 1])),
                     "domain_accuracy": float((p_test.argmax(1) == y_test).mean()),
                     "held_out_log_loss": float(log_loss(y_test, p_test)),
                     "w_held_out_source_mean": h["mean"], "w_held_out_source_ess_share": h["ess_share"],
                     "w_mean": v["mean"], "w_max": v["max"], "w_ess_share": v["ess_share"], "dev_ce_guarded": risk})
        if len(rows) % 24 == 0:
            print(f"calibration probe: {len(rows)} of 192 runs", flush=True)
    pd.DataFrame(rows).to_csv(CALIBRATION_TABLE, index=False, float_format="%.6g")
    print(f"Saved: {CALIBRATION_TABLE.relative_to(ROOT)}")


# ---------------------------------------------------------------- analyse

# DEV variants (all lower = better) and the two SRC variants; oracle = weighted F1 on target val (evaluation only).
DEV_VARIANTS = {"dev_ce_adatime": "DEV, CE, AdaTime (old)", "dev_ce_guarded": "DEV, CE, eta guarded (corrected)",
                "dev_01_guarded": "DEV, 0-1 error, eta guarded"}
SRC_CRITERIA = {"src_ce": "SRC CE", "src_macro_f1": "SRC macro-F1"}
HIGHER_IS_BETTER = {"src_ce": False, "src_macro_f1": True, "oracle": True, **{v: False for v in DEV_VARIANTS}}
WEIGHT_BAND = (0.5, 2.0)   # usability criterion 1: mean weight in this band ...
MIN_RUN_SHARE = 0.8        # ... in at least this share of the runs
MIN_SAME_CHOICE = 4        # usability criterion 3: the same choice for at least 4 of the 5 classifier seeds
T7_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)
SUMMARY_TABLE, SELECTION_TABLE = TABLES / "T12_dev_summary.csv", TABLES / "T12_dev_selection.csv"
STABILITY_TABLE, CORRELATION_TABLE = TABLES / "T12_dev_stability.csv", TABLES / "T12_dev_rank_correlation.csv"
USABILITY_TABLE = TABLES / "T12_dev_usability.csv"


def scores() -> pd.DataFrame:
    """One row per (run, classifier seed): DEV diagnostics, the stored SRC and the oracle on target val."""
    runs = pd.read_csv(RUNS_TABLE).rename(columns={"src_ce": "src_ce_here"})
    runs["variant"] = runs["variant"].astype(str)
    t7_criteria = pd.read_csv(TABLES / "T7_criteria.csv")
    t7_metrics = pd.read_csv(TABLES / "T7_metrics_all_splits.csv")
    t7 = t7_criteria[t7_criteria["convention"] == "paper"][["transfer", "variant", "src_val_ce", "src_val_macro_f1"]].merge(
        t7_metrics[(t7_metrics["convention"] == "paper") & (t7_metrics["split"] == "target_val")][["transfer", "variant", "weighted_f1"]],
        on=["transfer", "variant"], validate="one_to_one")
    t7 = t7.rename(columns={"src_val_ce": "src_ce", "src_val_macro_f1": "src_macro_f1", "weighted_f1": "oracle"})
    search = pd.read_csv(SEARCH / "criteria.csv")
    t10 = search[["transfer", "method", "combination", "src_ce", "src_macro_f1", "oracle_target_val_weighted_f1"]].rename(
        columns={"oracle_target_val_weighted_f1": "oracle"})
    t10["variant"] = t10["combination"].map(lambda i: f"c{int(i):03d}")
    parts = [runs[runs["study"] == "T7"].merge(t7, on=["transfer", "variant"], how="left", validate="many_to_one"),
             runs[runs["study"] == "T10"].merge(t10.drop(columns="combination"), on=["transfer", "method", "variant"],
                                                how="left", validate="many_to_one")]
    data = pd.concat(parts, ignore_index=True)
    if data["oracle"].isna().any() or len(data) != len(runs):
        raise SystemExit("runs without an oracle value or without stored scores")
    missing = int(data[["src_ce", "src_macro_f1"]].isna().any(axis=1).sum())
    if missing:  # the one run with non-finite outputs has no SRC cross-entropy; it counts as the worst value
        print(f"rows with a non-finite SRC value (counted as worst): {missing}")
    return data


def selection_tasks(data: pd.DataFrame) -> list[dict]:
    """Per study and method: the group task (criterion averaged over the transfers) and one task per transfer."""
    tasks = []
    for study, frame in data.groupby("study"):
        for method in ("deep_coral", "dann", "dsan"):
            pool = frame[frame["method"] == method]
            if study == "T7":
                pool = pool[pool["variant"].isin([f"paper_{method}_x{f:g}" for f in T7_FACTORS])]
            candidates = sorted(pool["variant"].unique())
            transfers = sorted(pool["transfer"].unique())
            tasks.append({"study": study, "method": method, "task": "group", "transfers": transfers, "candidates": candidates})
            tasks += [{"study": study, "method": method, "task": t, "transfers": [t], "candidates": candidates} for t in transfers]
    return tasks


def task_values(data: pd.DataFrame, task: dict, column: str, seed: int) -> pd.Series:
    """Criterion per candidate of a task (mean over the task's transfers; NaN if any transfer is NaN)."""
    rows = data[(data["study"] == task["study"]) & (data["method"] == task["method"]) & (data["seed"] == seed)
                & data["transfer"].isin(task["transfers"]) & data["variant"].isin(task["candidates"])]
    table = rows.pivot(index="variant", columns="transfer", values=column).reindex(task["candidates"])
    return table.mean(axis=1, skipna=False)


def oriented(values: pd.Series, column: str) -> pd.Series:
    """Higher = better; a criterion that could not be computed (NaN) counts as the worst value."""
    out = values if HIGHER_IS_BETTER[column] else -values
    return out.fillna(-np.inf)


def choose(values: pd.Series, column: str) -> str:
    score = oriented(values, column)
    return "" if not np.isfinite(score).any() else str(score.idxmax())


def selections(data: pd.DataFrame, tasks: list[dict]) -> pd.DataFrame:
    rows = []
    for task in tasks:
        oracle = task_values(data, task, "oracle", DEV_SEEDS[0])
        best = oracle.max()
        for column in (*SRC_CRITERIA, "oracle", *DEV_VARIANTS):
            for seed in (DEV_SEEDS if column in DEV_VARIANTS else DEV_SEEDS[:1]):
                values = task_values(data, task, column, seed)
                choice = choose(values, column)
                rows.append({"study": task["study"], "method": task["method"], "task": task["task"], "criterion": column,
                             "seed": seed if column in DEV_VARIANTS else "", "choice": choice,
                             "oracle_at_choice": float(oracle[choice]) if choice else math.nan,
                             "best_oracle": float(best), "gap_to_best": float(best - oracle[choice]) if choice else math.nan,
                             "n_candidates": len(task["candidates"]),
                             "n_not_computable": int(values.isna().sum())})
    return pd.DataFrame(rows)


def stability(selected: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (study, method, task, criterion), group in selected[selected["criterion"].isin(DEV_VARIANTS)].groupby(
            ["study", "method", "task", "criterion"], sort=False):
        counts = group["choice"].value_counts()
        rows.append({"study": study, "method": method, "task": task, "criterion": criterion, "seeds": len(group),
                     "most_frequent_choice": counts.index[0], "times_chosen": int(counts.iloc[0]),
                     "distinct_choices": int(len(counts)), "stable": bool(counts.iloc[0] >= MIN_SAME_CHOICE),
                     "choices": " ".join(group["choice"])})
    return pd.DataFrame(rows)


def rank_correlations(data: pd.DataFrame, tasks: list[dict]) -> pd.DataFrame:
    """Spearman correlation of each criterion (oriented: higher = better) with the oracle, per task and seed."""
    from scipy.stats import spearmanr
    rows = []
    for task in tasks:
        oracle = task_values(data, task, "oracle", DEV_SEEDS[0])
        for column in (*SRC_CRITERIA, *DEV_VARIANTS):
            for seed in (DEV_SEEDS if column in DEV_VARIANTS else DEV_SEEDS[:1]):
                values = oriented(task_values(data, task, column, seed), column)
                rho = float(spearmanr(values.to_numpy(), oracle.to_numpy()).statistic) if values.nunique() > 1 else math.nan
                rows.append({"study": task["study"], "method": task["method"], "task": task["task"], "criterion": column,
                             "seed": seed if column in DEV_VARIANTS else "", "spearman": rho,
                             "n_candidates": len(values), "n_not_computable": int(np.isinf(values).sum())})
    return pd.DataFrame(rows)


def share(mask: pd.Series) -> float:
    return float(mask.mean()) if len(mask) else math.nan


def summary(data: pd.DataFrame) -> pd.DataFrame:
    """Diagnostics of the domain classifier and the weights per study and method, over runs x seeds."""
    rows = []
    low, high = WEIGHT_BAND
    for (study, method), frame in [*data.groupby(["study", "method"]), *((("T7", "all"), data[data["study"] == "T7"]),
                                                                       (("T10", "all"), data[data["study"] == "T10"]))]:
        runs = frame.groupby(["transfer", "method", "variant"])
        row = {"study": study, "method": method, "runs": runs.ngroups, "run_seed_pairs": len(frame),
               "domain_accuracy_median": frame["domain_accuracy"].median(),
               "domain_accuracy_share_ge_0.95": share(frame["domain_accuracy"] >= 0.95),
               "domain_auc_median": frame["domain_auc"].median(), "domain_auc_share_ge_0.95": share(frame["domain_auc"] >= 0.95),
               "w_mean_median": frame["w_mean"].median(), "w_mean_min": frame["w_mean"].min(), "w_mean_max": frame["w_mean"].max(),
               "w_mean_share_in_band": share(frame["w_mean"].between(low, high)),
               "w_mean_share_in_band_seed52": share(frame.loc[frame["seed"] == 52, "w_mean"].between(low, high)),
               "w_max_max": frame["w_max"].max(), "ess_share_median": frame["w_ess_share"].median(),
               "ess_share_lt_0.1": share(frame["w_ess_share"] < 0.1),
               "held_out_source_w_mean_median": frame["w_held_out_source_mean"].median(),
               "held_out_source_w_mean_share_in_band": share(frame["w_held_out_source_mean"].between(low, high)),
               "held_out_source_ess_share_median": frame["w_held_out_source_ess_share"].median(),
               "weights_constant_pairs": int(frame["weights_constant"].sum()),
               "weights_not_finite_pairs": int((~frame["weights_finite"].astype(bool)).sum())}
        for column in DEV_VARIANTS:
            values = frame[column]
            signs = frame.assign(neg=values < 0, pos=values > 0).groupby(["transfer", "method", "variant"])
            row[f"{column}_negative_share"] = share(values < 0)
            row[f"{column}_not_computable_pairs"] = int(values.isna().sum())
            row[f"{column}_runs_negative_for_some_seed"] = int(signs["neg"].any().sum())
            row[f"{column}_runs_sign_changes"] = int((signs["neg"].any() & signs["pos"].any()).sum())
        stored = frame[(frame["seed"] == 52) & frame["stored_dev_risk"].notna()]
        if len(stored):
            here, there = stored["dev_ce_adatime"], stored["stored_dev_risk"]
            both = here.notna() & there.notna()
            row["stored_vs_here_runs"] = int(both.sum())
            row["stored_vs_here_rel_diff_median"] = float(((here - there).abs() / there.abs().clip(lower=1.0))[both].median())
            row["stored_vs_here_rel_diff_gt_0.01"] = share(((here - there).abs() / there.abs().clip(lower=1.0))[both] > 0.01)
            row["stored_vs_here_same_sign"] = share((np.sign(here) == np.sign(there))[both])
        rows.append(row)
    return pd.DataFrame(rows)


def usability(data: pd.DataFrame, stable: pd.DataFrame, correlations: pd.DataFrame) -> pd.DataFrame:
    """The four criteria fixed before the analysis, per study and DEV variant (T12 task, point 3)."""
    rows = []
    low, high = WEIGHT_BAND
    for study in ("T7", "T10"):
        frame = data[data["study"] == study]
        per_transfer = correlations[(correlations["study"] == study) & (correlations["task"] != "group")]
        src_rho = {c: float(per_transfer.loc[per_transfer["criterion"] == c, "spearman"].mean()) for c in SRC_CRITERIA}
        for column, label in DEV_VARIANTS.items():
            in_band = share(frame["w_mean"].between(low, high))
            negative = int((frame[column] < 0).sum())
            not_computable = int(frame[column].isna().sum())
            st = stable[(stable["study"] == study) & (stable["criterion"] == column)]
            rho = float(per_transfer.loc[per_transfer["criterion"] == column, "spearman"].mean())
            checks = [
                ("1 mean weight in [0.5, 2] in >= 80 % of the runs (run x seed)", f"{in_band:.3f}", in_band >= MIN_RUN_SHARE),
                ("2 DEV never negative (run x seed)", f"{negative} negative, {not_computable} not computable", negative == 0),
                ("3 same choice for >= 4 of 5 seeds in every selection task",
                 f"{int(st['stable'].sum())} of {len(st)} tasks (group tasks: {int(st.loc[st['task'] == 'group', 'stable'].sum())} "
                 f"of {int((st['task'] == 'group').sum())})", bool(st["stable"].all())),
                ("4 mean Spearman with the oracle (target val) >= SRC",
                 f"{rho:.3f} vs SRC CE {src_rho['src_ce']:.3f}, SRC macro-F1 {src_rho['src_macro_f1']:.3f}",
                 bool(rho >= max(src_rho.values())))]
            for criterion, value, ok in checks:
                rows.append({"study": study, "variant": column, "label": label, "criterion": criterion, "value": value,
                             "met": "yes" if ok else "no"})
            rows.append({"study": study, "variant": column, "label": label, "criterion": "usable (all four met)",
                         "value": "", "met": "yes" if all(ok for _, _, ok in checks) else "no"})
    return pd.DataFrame(rows)


def analyse() -> None:
    tables = check_output_dir(TABLES)
    data = scores()
    tasks = selection_tasks(data)
    selected = selections(data, tasks)
    stable = stability(selected)
    correlations = rank_correlations(data, tasks)
    diagnostics = summary(data)
    usable = usability(data, stable, correlations)
    for frame, path in ((diagnostics, SUMMARY_TABLE), (selected, SELECTION_TABLE), (stable, STABILITY_TABLE),
                        (correlations, CORRELATION_TABLE), (usable, USABILITY_TABLE)):
        frame.to_csv(path, index=False, float_format="%.6g")
        print(f"Saved: {path.relative_to(ROOT)} ({len(frame)} rows)")
    print(usable.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["compute", "validate", "calibration", "analyse"])
    parser.add_argument("--device", default="mps", help="device for the features (the domain classifier runs on the CPU)")
    parser.add_argument("--studies", nargs="+", default=["T7", "T10"], choices=["T7", "T10"])
    parser.add_argument("--threads", type=int, default=4, help="CPU threads of the domain classifiers")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.step == "compute":
        compute(torch.device(args.device), args.studies)
    elif args.step == "validate":
        validate(torch.device(args.device))
    elif args.step == "calibration":
        calibration_probe(torch.device(args.device))
    else:
        analyse()


if __name__ == "__main__":
    main()
