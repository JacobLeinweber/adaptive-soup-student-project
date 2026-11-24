"""Checks of the imported hyperparameter search (T10) and the device check of combination 0.

Reads results/hp_search/cross_dataset_seed52/ (unpacked from the archive of the CUDA machine) and changes nothing
there. Checks:
    provenance     device, PyTorch version, code commit (tag hp-search-v1) and settings of every run
    completeness   combinations finished for all 18 transfer-method pairs (k) and the unfinished ones
    flags          failed runs, non-finite training losses or outputs, DSAN steps with a non-finite kernel matrix and
                   collapse (weighted F1 on source test below 20 %, the T7 rule; source labels only), per method and
                   learning rate
    consistency    criteria.csv and report_only_target.csv against every result.json and report_only.json, metrics
                   recomputed from the stored predictions, DEV recomputed from the stored weights and errors
    checkpoints    a sample of checkpoints loaded strictly and predicted again on this machine
Device check: combination 0 (CUDA) against the Stage-2 runs of seed 52 (MPS) for the 18 pairs. Both checkpoints are
evaluated here with the same code (weighted F1 on source test and target test, SRC, DEV with classifier seed 52,
FST and oracle), so their difference is the effect of the training device. The stored CUDA values against their
evaluation here give the effect of the evaluation device. As a yardstick, the spread over the five seeds of the
shared starting point (results/shared_init, the same start model) is listed per pair.

Target labels are read for scoring only; nothing is selected here.
Tables in results/tables/: T10_import_checks.csv, T10_import_flags.csv, T10_device_check.csv,
T10_device_check_summary.csv.

Example: python make_hp_search_check.py
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.training.train_transfer import ROOT
from uda.criteria import dev_value, features_and_logits, per_window_ce
from uda.data import check_output_dir, get_transfer, load_label_map, load_labeled, load_source_only_model, load_unlabeled, sha256
from uda.evaluation import compute_metrics
from uda.hp_search import OUTPUT_SPLITS, combinations, config_digest, dev_with_raw, load_config, split_scores

SEARCH = ROOT / "results" / "hp_search" / "cross_dataset_seed52"
CONFIG = ROOT / "configs" / "hp_search_cross_dataset.json"
TABLES = ROOT / "results" / "tables"
SHARED_RUNS = ROOT / "results" / "shared_init" / "tables" / "T3_runs_all_splits.csv"
TAG = "hp-search-v1"
RUN_FILES = ("model_last.pt", "train_log.csv", "outputs.npz", "report_only.json", "result.json")
COLLAPSE_WF1 = 0.2   # T7: weighted F1 on source test below 20 %, the model collapses on the labelled source as well
SAMPLE_RUNS = 36     # random checkpoints (besides combination 0) that are loaded and predicted again
SAMPLE_SEED = 52
CONSTANT_WEIGHTS = 1e-12  # relative SD of the DEV weights below which they are equal up to rounding
METRIC_KEYS = ("n_windows", "accuracy", "macro_f1", "weighted_f1", "balanced_accuracy")
SETTING_KEYS = ("search", "combination", "origin", "method", "transfer", "learning_rate", "source_ce_weight",
                "alignment_weight", "epochs")


def git_commit(ref: str) -> str:
    return subprocess.run(["git", "-c", "core.trustctime=false", "rev-parse", f"{ref}^{{commit}}"], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout.strip()


def all_labels(transfer) -> dict[str, np.ndarray]:
    """True labels of the six splits (source and target, train/val/test), label maps checked against the checkpoint."""
    label_map = load_label_map(transfer)
    labels = {}
    for domain, name in (("source", transfer.source), ("target", transfer.target)):
        _, by_split, meta = load_labeled(transfer.family, name)
        if meta["label_map"] != label_map:
            raise ValueError(f"Label map of {name} does not match the checkpoint of {transfer.name}")
        labels.update({f"{domain}_{split}": np.asarray(by_split[split], dtype=np.int64) for split in ("train", "val", "test")})
    return labels


def planned(config: dict) -> list[tuple[int, str, str]]:
    return [(c.id, method, transfer) for c in combinations(config, config["methods"][0])
            for transfer in config["transfers"] for method in config["methods"]]


def folder_of(combination: int, method: str, transfer: str) -> Path:
    return SEARCH / "runs" / f"c{combination:03d}" / method / transfer


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def close(a, b, tol: float = 1e-9) -> bool:
    """Numbers equal up to a relative tolerance."""
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def as_csv_text(value) -> str:
    """A JSON value as csv.DictWriter wrote it into criteria.csv (str of the value, empty for None)."""
    return "" if value is None else str(value)


class Checks:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, group: str, check: str, value, ok: bool | None = None, detail: str = "") -> None:
        self.rows.append({"group": group, "check": check, "value": value,
                          "ok": "" if ok is None else ("yes" if ok else "NO"), "detail": detail})


# ---------------------------------------------------------------- import checks

def scan(config: dict, checks: Checks) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    """Every planned run: files present, result.json and report_only.json; completeness per combination."""
    rows, results, reports = [], [], []
    expected_dirs = set()
    for combination, method, transfer in planned(config):
        folder = folder_of(combination, method, transfer)
        expected_dirs.add(folder)
        needed = [*RUN_FILES, *(["discriminator_last.pt"] if method == "dann" else [])]
        missing = [name for name in needed if not (folder / name).is_file()]
        result = read_json(folder / "result.json")
        report = read_json(folder / "report_only.json")
        finished = result is not None and report is not None and not missing
        rows.append({"combination": combination, "method": method, "transfer": transfer, "finished": finished,
                     "missing_files": " ".join(missing), "error_json": (folder / "error.json").is_file(),
                     "tmp_files": sum(1 for p in folder.glob("*.tmp.*")) if folder.is_dir() else 0})
        if result is not None:
            results.append(result)
        if report is not None:
            reports.append(report)
    found_dirs = {p.parent for p in (SEARCH / "runs").glob("c*/*/*/result.json")}
    status = pd.DataFrame(rows)
    per_combination = status.groupby("combination")["finished"].sum()
    complete = sorted(int(c) for c, n in per_combination.items() if n == len(config["methods"]) * len(config["transfers"]))
    incomplete = sorted(set(per_combination.index) - set(complete))
    checks.add("completeness", "planned runs", len(status))
    checks.add("completeness", "finished runs (result.json, report_only.json and all files present)",
               int(status["finished"].sum()), bool(status["finished"].all()))
    checks.add("completeness", "k = combinations finished for all 18 transfer-method pairs", len(complete),
               len(complete) == len(per_combination), f"{complete[0]}-{complete[-1]}" if complete else "")
    checks.add("completeness", "incomplete combinations (excluded)", len(incomplete), not incomplete,
               " ".join(f"c{c:03d}: {int(per_combination[c])}/18" for c in incomplete))
    checks.add("completeness", "runs with error.json", int(status["error_json"].sum()), not status["error_json"].any())
    checks.add("completeness", "left-over temporary files in run folders", int(status["tmp_files"].sum()),
               not status["tmp_files"].any())
    checks.add("completeness", "run folders with result.json outside the plan", len(found_dirs - expected_dirs),
               not (found_dirs - expected_dirs))
    errors_log = SEARCH / "errors.log"
    checks.add("completeness", "errors.log present", errors_log.is_file(), None,
               f"{len(errors_log.read_text().splitlines())} lines" if errors_log.is_file() else "no failed run was logged")
    return status, results, reports


def provenance(config: dict, results: pd.DataFrame, checks: Checks) -> None:
    tag_commit = git_commit(TAG)
    commits = results["repository_commit"].value_counts()
    checks.add("provenance", f"code commit of every run = tag {TAG}", " ".join(commits.index), set(commits.index) == {tag_commit},
               f"{TAG} = {tag_commit}")
    for column, expected in (("device", {"cuda"}), ("torch", None), ("cuda", None), ("python", None), ("numpy", None),
                             ("sklearn", None), ("platform", None), ("device_name", None), ("cudnn", None),
                             ("cudnn_allow_tf32", None), ("matmul_allow_tf32", None), ("cudnn_deterministic", None),
                             ("cudnn_benchmark", None)):
        values = results[column].astype(str).value_counts()
        ok = (set(values.index) == expected) if expected else len(values) == 1
        checks.add("provenance", f"{column} (all runs)", "; ".join(f"{v} ({n})" for v, n in values.items()), ok)
    search = read_json(SEARCH / "search_config.json") or {}
    checks.add("provenance", "search_config.json: configuration digest = configs/hp_search_cross_dataset.json",
               search.get("config_sha256", ""), search.get("config_sha256") == config_digest(config))
    checks.add("provenance", "search_config.json: commit and epochs", f"{search.get('repository_commit')} / {search.get('epochs')}",
               search.get("repository_commit") == tag_commit and search.get("epochs") == config["fixed"]["epochs"])
    # Settings of every run against the configuration.
    combos = {method: {c.id: c for c in combinations(config, method)} for method in config["methods"]}
    wrong = 0
    for row in results.itertuples():
        c = combos[row.method][row.combination]
        wrong += not (row.origin == c.origin and row.learning_rate == c.learning_rate
                      and row.source_ce_weight == c.source_ce_weight and row.alignment_weight == c.alignment_weight)
    checks.add("provenance", "runs whose learning rate, source weight or alignment weight differ from the configuration", wrong, wrong == 0)
    fixed = config["fixed"]
    other = int(((results["epochs"] != fixed["epochs"]) | (results["batch_size"] != fixed["batch_size"])
                 | (results["weight_decay"] != fixed["weight_decay"]) | (results["seed"] != config["seed"])
                 | (results["dev_seed"] != config["dev"]["seed"])).sum())
    checks.add("provenance", "runs with other epochs, batch size, weight decay, seed or DEV seed", other, other == 0)
    # Start checkpoints: hash in every run = hash in the configuration = the local file.
    hashes = {entry["path"]: entry["sha256"] for entry in config["inputs"] if "sha256" in entry}
    bad = 0
    for path, group in results.groupby("init_checkpoint"):
        local = sha256(ROOT / path)
        bad += int((group["init_checkpoint_sha256"] != hashes.get(path)).sum() + (local != hashes.get(path)) * len(group))
    checks.add("provenance", "start checkpoints: SHA-256 in the run = configuration = local file", "mismatches: " + str(bad), bad == 0)
    seconds = results["total_seconds"].sum()
    checks.add("provenance", "time span of the search (UTC) and summed run time",
               f"{results['started_utc'].min()[:19]} to {results['finished_utc'].max()[:19]}", None, f"{seconds / 3600:.2f} h of runs")


def flags(config: dict, results: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """Failed and flagged runs per method and learning rate."""
    data = results.copy()
    data["collapsed"] = data["source_test_weighted_f1"] < COLLAPSE_WF1
    data["nonfinite"] = data["nonfinite_training_loss"].astype(bool) | data["nonfinite_outputs"].astype(bool)
    data["lmmd_nan"] = data["lmmd_nan_steps"].fillna(0) > 0
    data["dev_not_finite"] = ~data["dev_weights_finite"].astype(bool) | ~np.isfinite(data["dev_risk"].astype(float))
    rows = []
    for (method, lr), group in data.groupby(["method", "learning_rate"]):
        rows.append({"method": method, "learning_rate": lr, "runs": len(group),
                     "failed": 0,  # filled below from the run status
                     "nonfinite_loss_or_outputs": int(group["nonfinite"].sum()),
                     "dev_not_finite": int(group["dev_not_finite"].sum()),
                     "dsan_lmmd_nan_steps_gt0": int(group["lmmd_nan"].sum()) if method == "dsan" else "",
                     f"collapsed_source_test_wf1_lt_{int(COLLAPSE_WF1 * 100)}": int(group["collapsed"].sum()),
                     "collapsed_share": float(group["collapsed"].mean()),
                     "median_source_test_weighted_f1": float(group["source_test_weighted_f1"].median()),
                     "median_src_macro_f1": float(group["src_macro_f1"].median())})
    table = pd.DataFrame(rows)
    failed = status[~status["finished"]]
    rates = {method: {c.id: c.learning_rate for c in combinations(config, method)} for method in config["methods"]}
    for row in failed.itertuples():  # unfinished runs have no result.json, so their learning rate comes from the plan
        lr = rates[row.method][row.combination]
        if not ((table["method"] == row.method) & (table["learning_rate"] == lr)).any():
            table.loc[len(table)] = {"method": row.method, "learning_rate": lr, "runs": 0, "failed": 0}
        table.loc[(table["method"] == row.method) & (table["learning_rate"] == lr), "failed"] += 1
    totals = table.groupby("method", as_index=False).sum(numeric_only=True)
    totals["learning_rate"] = "all"
    totals["collapsed_share"] = totals[f"collapsed_source_test_wf1_lt_{int(COLLAPSE_WF1 * 100)}"] / totals["runs"]
    totals["median_source_test_weighted_f1"] = [float(data.loc[data["method"] == m, "source_test_weighted_f1"].median()) for m in totals["method"]]
    totals["median_src_macro_f1"] = [float(data.loc[data["method"] == m, "src_macro_f1"].median()) for m in totals["method"]]
    totals["dsan_lmmd_nan_steps_gt0"] = [int(data.loc[data["method"] == "dsan", "lmmd_nan"].sum()) if m == "dsan" else "" for m in totals["method"]]
    return pd.concat([table, totals], ignore_index=True)


def consistency(config: dict, results: list[dict], reports: list[dict], checks: Checks) -> None:
    key = ("combination", "method", "transfer")
    criteria = pd.read_csv(SEARCH / "criteria.csv", dtype=str, keep_default_na=False)
    report_csv = pd.read_csv(SEARCH / "report_only_target.csv", dtype=str, keep_default_na=False)
    for name, table, rows in (("criteria.csv", criteria, results), ("report_only_target.csv", report_csv, reports)):
        by_key = {(int(r["combination"]), r["method"], r["transfer"]): r for r in rows}
        csv_keys = [(int(c), m, t) for c, m, t in zip(table["combination"], table["method"], table["transfer"])]
        checks.add("consistency", f"{name}: rows, unique runs, runs with a JSON file",
                   f"{len(table)}, {len(set(csv_keys))}, {len(by_key)}",
                   len(table) == len(set(csv_keys)) == len(by_key) and set(csv_keys) == set(by_key))
        bad_cells, first = 0, ""
        for index, run in enumerate(csv_keys):
            source = by_key.get(run, {})
            for column in table.columns:
                if table.at[index, column] != as_csv_text(source.get(column)):
                    bad_cells += 1
                    first = first or f"{run} {column}: csv {table.at[index, column]!r} json {source.get(column)!r}"
        checks.add("consistency", f"{name}: cells that differ from the JSON file of the run (text exactly)", bad_cells,
                   bad_cells == 0, first or f"{len(table)} runs x {len(table.columns)} columns")
    target_columns = [c for c in criteria.columns if c.startswith(("target_train", "target_test"))]
    checks.add("consistency", "criteria.csv: columns of target train or target test", len(target_columns), not target_columns)
    same = sorted(map(tuple, criteria[list(key)].to_numpy())) == sorted(map(tuple, report_csv[list(key)].to_numpy()))
    checks.add("consistency", "criteria.csv and report_only_target.csv contain the same runs", same, same)
    windows = sorted({r["fst_n_windows"] for r in results})
    checks.add("consistency", "FST windows per run", " ".join(map(str, windows)), windows == [25])

    # Metrics from the stored predictions, DEV from the stored weights and errors.
    shots = {target: np.asarray(entry["indices"], dtype=np.int64) for target, entry in config["few_shot"]["selection"].items()}
    by_run = {(r["combination"], r["method"], r["transfer"]): r for r in results}
    by_report = {(r["combination"], r["method"], r["transfer"]): r for r in reports}
    metric_bad, dev_bad, weight_bad, n, constant, nearly_constant = 0, 0, 0, 0, 0, 0
    worst_dev, nearly_constant_diff = 0.0, 0.0
    for transfer_name in config["transfers"]:
        transfer = get_transfer(transfer_name)
        labels = all_labels(transfer)
        num_classes = len(load_label_map(transfer))
        for (combination, method, name), row in by_run.items():
            if name != transfer_name:
                continue
            n += 1
            with np.load(folder_of(combination, method, name) / "outputs.npz") as stored:
                pred = {split: stored[f"y_pred_{split}"] for split in OUTPUT_SPLITS}
                weights, errors = stored["dev_weights"], stored["source_val_ce"]
            report = by_report[(combination, method, name)]
            expected = {"src": compute_metrics(labels["source_val"], pred["source_val"], num_classes),
                        "source_test": compute_metrics(labels["source_test"], pred["source_test"], num_classes),
                        "fst": compute_metrics(labels["target_val"][shots[transfer.target]], pred["target_val"][shots[transfer.target]], num_classes),
                        "oracle_target_val": compute_metrics(labels["target_val"], pred["target_val"], num_classes)}
            for prefix, values in expected.items():
                metric_bad += sum(not close(values[k], row[f"{prefix}_{k}"]) for k in METRIC_KEYS)
            for split in ("target_train", "target_test"):
                values = compute_metrics(labels[split], pred[split], num_classes)
                metric_bad += sum(not close(values[k], report[f"{split}_{k}"]) for k in METRIC_KEYS)
            if row["dev_weights_finite"]:
                with np.errstate(divide="ignore", invalid="ignore"):
                    risk, eta = dev_value(weights, errors)
                    spread = float(np.std(weights) / abs(np.mean(weights)))
                if spread == 0.0:
                    constant += 1  # all weights identical: Var(W) = 0, eta = 0/0, DEV is NaN
                    dev_bad += not (math.isnan(risk) and math.isnan(row["dev_risk"]))
                elif spread < CONSTANT_WEIGHTS:
                    nearly_constant += 1  # weights equal up to rounding: eta is a ratio of rounding errors
                    nearly_constant_diff = max(nearly_constant_diff, abs(risk - row["dev_risk"]) / max(1.0, abs(row["dev_risk"])))
                else:
                    dev_bad += not (close(risk, row["dev_risk"], 1e-9) and close(eta, row["dev_eta"], 1e-9))
                    worst_dev = max(worst_dev, abs(risk - row["dev_risk"]) / max(1.0, abs(row["dev_risk"])))
                weight_bad += not (close(float(weights.mean()), row["dev_weight_mean"], 1e-12)
                                   and close(float(weights.max()), row["dev_weight_max"], 1e-12))
            else:
                weight_bad += bool(np.isfinite(weights).all())
    checks.add("consistency", "metrics recomputed from the stored predictions (source val, source test, FST, oracle, "
               "target train, target test) that differ", metric_bad, metric_bad == 0, f"{n} runs x 6 splits x 5 metrics")
    checks.add("consistency", "DEV and eta recomputed from the stored weights and source-val CE that differ "
               "(relative 1e-9; runs with varying weights)", dev_bad, dev_bad == 0,
               f"largest relative difference {worst_dev:.3g} (BLAS of another machine)")
    checks.add("consistency", "runs whose DEV weights are all identical (Var(W) = 0, eta = 0/0, DEV = NaN)", constant, None,
               "collapsed models with constant features")
    checks.add("consistency", f"runs whose DEV weights are identical up to rounding (SD/mean < {CONSTANT_WEIGHTS:g}): "
               "DEV is not reproducible", nearly_constant, None,
               f"largest relative difference of DEV here vs stored {nearly_constant_diff:.3g}: eta = Cov/Var of rounding errors")
    checks.add("consistency", "mean and maximum of the stored DEV weights that differ from result.json", weight_bad, weight_bad == 0)


def checkpoint_sample(config: dict, results: pd.DataFrame, device: torch.device, checks: Checks) -> None:
    """Load a sample of checkpoints strictly and predict the five splits again; compare with outputs.npz."""
    rng = np.random.default_rng(SAMPLE_SEED)
    pool = results[results["combination"] != 0][["combination", "method", "transfer"]].to_records(index=False)
    sample = [tuple(pool[i]) for i in sorted(rng.choice(len(pool), size=SAMPLE_RUNS, replace=False))]
    sample += [tuple(r) for r in results[results["combination"] == 0][["combination", "method", "transfer"]].to_records(index=False)]
    agreement, ce_diff, discriminators = [], [], 0
    data = {}
    for combination, method, name in sample:
        transfer = get_transfer(name)
        if name not in data:
            source_x, _, _ = load_labeled(transfer.family, transfer.source)
            data[name] = (source_x, load_unlabeled(transfer.family, transfer.target), all_labels(transfer))
        source_x, target_x, labels = data[name]
        folder = folder_of(int(combination), method, name)
        model = load_source_only_model(transfer, folder / "model_last.pt").to(device)  # strict loading
        if method == "dann":
            state = torch.load(folder / "discriminator_last.pt", map_location="cpu", weights_only=True)
            discriminators += bool(state) and all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point())
        with np.load(folder / "outputs.npz") as stored:
            for split in OUTPUT_SPLITS:
                domain, part = split.split("_")
                _, logits = features_and_logits(model, (source_x if domain == "source" else target_x)[part], device)
                agreement.append(float((logits.argmax(1) == stored[f"y_pred_{split}"]).mean()))
                if split == "source_val":
                    ce_diff.append(float(np.max(np.abs(per_window_ce(logits, labels["source_val"]) - stored["source_val_ce"]))))
    checks.add("checkpoints", "checkpoints loaded strictly (random sample + all of combination 0)", len(sample), True,
               f"{SAMPLE_RUNS} random (seed {SAMPLE_SEED}) + {len(sample) - SAMPLE_RUNS} of combination 0")
    checks.add("checkpoints", "DANN discriminators in the sample loaded with finite weights", discriminators, None)
    checks.add("checkpoints", f"agreement of predictions here ({device.type}) with outputs.npz, min / mean over runs x splits",
               f"{min(agreement):.4f} / {np.mean(agreement):.5f}", min(agreement) > 0.99)
    checks.add("checkpoints", "source-val CE per window here against outputs.npz, largest difference",
               f"{max(ce_diff):.3g}", max(ce_diff) < 0.05, "CUDA used TF32 in the convolutions")


# ---------------------------------------------------------------- device check

def evaluate(model, transfer, inputs: dict, shots: np.ndarray, device: torch.device, dev_seed: int) -> dict:
    source_x, target_x, labels = inputs
    num_classes = len(load_label_map(transfer))
    features, logits = {}, {}
    for split in ("source_train", *OUTPUT_SPLITS):
        domain, part = split.split("_")
        features[split], logits[split] = features_and_logits(model, (source_x if domain == "source" else target_x)[part], device)
    errors = per_window_ce(logits["source_val"], labels["source_val"])
    dev, _ = dev_with_raw(features["source_train"], features["target_train"], features["source_val"], errors, dev_seed)
    out = {**split_scores("src", logits["source_val"], labels["source_val"], num_classes),
           **split_scores("source_test", logits["source_test"], labels["source_test"], num_classes),
           **split_scores("fst", logits["target_val"][shots], labels["target_val"][shots], num_classes),
           **split_scores("oracle_target_val", logits["target_val"], labels["target_val"], num_classes),
           **split_scores("target_test", logits["target_test"], labels["target_test"], num_classes),
           "dev_risk": dev["dev_risk"], "dev_weight_mean": dev["dev_weight_mean"], "dev_lr": dev["dev_lr"]}
    out["_pred_target_test"] = logits["target_test"].argmax(1)
    out["_pred_source_test"] = logits["source_test"].argmax(1)
    return out


DEVICE_COLUMNS = {"source_test_weighted_f1": "WF1 source test", "target_test_weighted_f1": "WF1 target test",
                  "src_ce": "SRC CE", "src_macro_f1": "SRC macro-F1", "dev_risk": "DEV (seed 52)",
                  "dev_weight_mean": "mean DEV weight", "fst_weighted_f1": "FST WF1", "oracle_target_val_weighted_f1": "oracle WF1"}


def device_check(config: dict, results: pd.DataFrame, reports: pd.DataFrame, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame]:
    stored_rows = {(r["method"], r["transfer"]): r for r in results[results["combination"] == 0].to_dict("records")}
    stored_reports = {(r["method"], r["transfer"]): r for r in reports[reports["combination"] == 0].to_dict("records")}
    shared = pd.read_csv(SHARED_RUNS)
    rows = []
    for name in config["transfers"]:
        transfer = get_transfer(name)
        source_x, _, _ = load_labeled(transfer.family, transfer.source)
        inputs = (source_x, load_unlabeled(transfer.family, transfer.target), all_labels(transfer))
        shots = np.asarray(config["few_shot"]["selection"][transfer.target]["indices"], dtype=np.int64)
        for method in config["methods"]:
            cuda_path = folder_of(0, method, name) / "model_last.pt"
            mps_folder = ROOT / "results" / method / f"seed_{config['seed']}" / name
            mps_config = read_json(mps_folder / "config.json")
            cuda_model = load_source_only_model(transfer, cuda_path).to(device)
            mps_model = load_source_only_model(transfer, mps_folder / "model_last.pt").to(device)
            a = evaluate(cuda_model, transfer, inputs, shots, device, config["dev"]["seed"])
            b = evaluate(mps_model, transfer, inputs, shots, device, config["dev"]["seed"])
            with np.load(mps_folder / "predictions" / "target_test.npz") as stored:
                mps_stored_agreement = float((b["_pred_target_test"] == stored["y_pred"]).mean())
            cuda_state = torch.load(cuda_path, map_location="cpu", weights_only=True)
            mps_state = torch.load(mps_folder / "model_last.pt", map_location="cpu", weights_only=True)
            keys = [k for k, v in mps_state.items() if v.is_floating_point()]
            distance = math.sqrt(sum(float(((cuda_state[k].double() - mps_state[k].double()) ** 2).sum()) for k in keys))
            norm = math.sqrt(sum(float((mps_state[k].double() ** 2).sum()) for k in keys))
            stored_cuda = {**stored_rows[(method, name)], **stored_reports[(method, name)]}
            row = {"method": method, "transfer": name, "mps_device": mps_config.get("device"), "mps_commit": mps_config.get("repository_commit"),
                   "relative_parameter_distance": distance / norm,
                   "target_test_prediction_agreement": float((a["_pred_target_test"] == b["_pred_target_test"]).mean()),
                   "source_test_prediction_agreement": float((a["_pred_source_test"] == b["_pred_source_test"]).mean()),
                   "mps_rerun_vs_stored_stage2_agreement": mps_stored_agreement,
                   "dev_lr_cuda": a["dev_lr"], "dev_lr_mps": b["dev_lr"]}
            for column in DEVICE_COLUMNS:
                row[f"{column}_cuda_stored"] = stored_cuda[column]
                row[f"{column}_cuda_here"] = a[column]
                row[f"{column}_mps_here"] = b[column]
                row[f"{column}_diff_training_device"] = a[column] - b[column]      # CUDA model - MPS model, both evaluated here
                row[f"{column}_diff_evaluation_device"] = stored_cuda[column] - a[column]  # CUDA model: on CUDA - here
            for split in ("source_test", "target_test"):
                seeds = shared[(shared["variant"] == method) & (shared["transfer"] == name) & (shared["split"] == split)]
                row[f"{split}_weighted_f1_sd_over_shared_seeds"] = float(seeds["weighted_f1"].std(ddof=1))
                row[f"{split}_n_shared_seeds"] = int(seeds["seed"].nunique())
            rows.append(row)
        print(f"device check done: {name}", flush=True)
    table = pd.DataFrame(rows)
    summary = []
    for column, label in DEVICE_COLUMNS.items():
        for effect in ("training_device", "evaluation_device"):
            d = table[f"{column}_diff_{effect}"].abs()
            summary.append({"quantity": label, "column": column, "effect": effect, "median_abs_diff": float(d.median()),
                            "mean_abs_diff": float(d.mean()), "max_abs_diff": float(d.max()),
                            "pairs_identical": int((d == 0).sum()), "pairs": len(d)})
    for split in ("source_test", "target_test"):
        sd = table[f"{split}_weighted_f1_sd_over_shared_seeds"]
        summary.append({"quantity": f"WF1 {split.replace('_', ' ')}: SD over the 5 seeds of the shared start (yardstick)",
                        "column": f"{split}_weighted_f1", "effect": "seed (shared start, MPS)", "median_abs_diff": float(sd.median()),
                        "mean_abs_diff": float(sd.mean()), "max_abs_diff": float(sd.max()), "pairs_identical": "", "pairs": len(sd)})
    for column in ("relative_parameter_distance", "target_test_prediction_agreement", "source_test_prediction_agreement",
                   "mps_rerun_vs_stored_stage2_agreement"):
        summary.append({"quantity": column.replace("_", " "), "column": column, "effect": "training_device",
                        "median_abs_diff": float(table[column].median()), "mean_abs_diff": float(table[column].mean()),
                        "max_abs_diff": float(table[column].max()), "pairs_identical": "", "pairs": len(table)})
    summary.append({"quantity": "DEV classifier learning rate equal (CUDA model, MPS model)", "column": "dev_lr",
                    "effect": "training_device", "median_abs_diff": "", "mean_abs_diff": "", "max_abs_diff": "",
                    "pairs_identical": int((table["dev_lr_cuda"] == table["dev_lr_mps"]).sum()), "pairs": len(table)})
    sign = (np.sign(table["dev_risk_cuda_here"]) == np.sign(table["dev_risk_mps_here"]))
    summary.append({"quantity": "DEV with the same sign (CUDA model, MPS model)", "column": "dev_risk", "effect": "training_device",
                    "median_abs_diff": "", "mean_abs_diff": "", "max_abs_diff": "", "pairs_identical": int(sign.sum()), "pairs": len(table)})
    return table, pd.DataFrame(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="mps", help="device for the predictions on this machine")
    parser.add_argument("--skip-device-check", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    tables = check_output_dir(TABLES)
    config = load_config(CONFIG)
    checks = Checks()
    status, raw_results, raw_reports = scan(config, checks)
    results, reports = pd.DataFrame(raw_results), pd.DataFrame(raw_reports)
    provenance(config, results, checks)
    flag_table = flags(config, results, status)
    consistency(config, raw_results, raw_reports, checks)
    checkpoint_sample(config, results, device, checks)
    pd.DataFrame(checks.rows).to_csv(tables / "T10_import_checks.csv", index=False)
    flag_table.to_csv(tables / "T10_import_flags.csv", index=False, float_format="%.6f")
    print(pd.DataFrame(checks.rows).to_string(index=False, max_colwidth=90))
    print(flag_table.to_string(index=False))
    if not args.skip_device_check:
        table, summary = device_check(config, results, reports, device)
        table.to_csv(tables / "T10_device_check.csv", index=False, float_format="%.8g")
        summary.to_csv(tables / "T10_device_check_summary.csv", index=False, float_format="%.6g")
        print(summary.to_string(index=False))
    for name in ("T10_import_checks.csv", "T10_import_flags.csv", "T10_device_check.csv", "T10_device_check_summary.csv"):
        if (tables / name).is_file():
            print("Saved:", (tables / name).relative_to(ROOT))


if __name__ == "__main__":
    main()
