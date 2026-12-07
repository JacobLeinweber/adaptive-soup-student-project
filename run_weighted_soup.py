"""Weighted iterative soup (Deep CORAL + DANN + DSAN): composition grid (C3) and label-free composition (C2).

The three branches use the hyperparameters chosen by --selection-criterion from the cross-dataset search
(default dev_risk: combinations 73 / 33 / 13, as results/hp_tuned_dev_risk). Only the weights of the averaging
step change; training, seeds and start models are those of run_iterative_soup.py. Weights are given in the
order (deep_coral, dann, dsan).

Weight points (see uda/composition.py):
    grid  10 points in steps of 1/6 without zero shares; w_2-2-2 is the uniform reference
    c2    one point from SHOT's information-maximization score of the finished single-method models on
          target train (no labels), median over transfers and seeds. The single-method checkpoints are read
          from results/hp_tuned_<criterion>/<method>/; missing ones are trained first with the same settings.

Stages:
    --stage test   PAMAP2_to_RealWorld and MHEALTH_to_PAMAP2 (the hard transfer), seeds 52 and 100
    --stage full   all six cross-dataset transfers, seeds 52, 100, 445, 545, 881
    --transfers / --seeds override the stage.

Every soup run stores its label-free criteria (DEV risk, source-val cross-entropy, information maximization
on target train) in criteria.json. make_weighted_soup_tables.py selects the most stable weight point from
them and writes the report tables (only that script reads target labels).

Examples:
    python run_weighted_soup.py --stage test --device cuda
    python run_weighted_soup.py --stage full --device cuda
    python run_weighted_soup.py --stage test --device mps --weights c2 --merge-frequency minibatch --epochs 1
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from make_weighted_soup_tables import compile_tables
from run_hp_soup_experiment import (
    CROSS_DATASET_TRANSFERS,
    DEFAULT_CRITERIA,
    SELECTION_CRITERIA,
    method_parameters,
    select_hyperparameters,
    train_tuned_model,
    tuned_root_name,
)
from run_iterative_soup import run_iterative_soup_one
from src.training.experiments import Transfer
from src.training.train_transfer import ROOT
from src.training.utils import write_json
from uda import runs
from uda.composition import (
    METHODS,
    aggregate_weights,
    information_maximization,
    normalize_scores,
    sixths_to_weights,
    weight_grid,
    weight_label,
)
from uda.criteria import features_and_logits, per_window_ce
from uda.data import check_output_dir, load_labeled, load_source_only_model, load_unlabeled, sha256
from uda.hp_search import dev_with_raw, load_config
from uda.runs import SEEDS, clean_commit, environment, source_only_checkpoint

TEST_TRANSFERS = ("PAMAP2_to_RealWorld", "MHEALTH_to_PAMAP2")
TEST_SEEDS = (52, 100)
FREQUENCIES = ("epoch", "minibatch")
VARIANT = {"epoch": "iterative_soup", "minibatch": "iterative_soup_minibatch"}
SEARCH_CONFIG = ROOT / "configs" / "hp_search_cross_dataset.json"


def weighted_root_name(criterion: str) -> str:
    return f"weighted_soup_{criterion}"


def single_model_dir(results_root: Path, criterion: str, method: str, transfer: Transfer, seed: int) -> Path:
    return results_root / tuned_root_name(criterion) / method / f"seed_{seed}" / transfer.name


def c2_weights(results_root: Path, criterion: str, selection: dict, transfers: tuple[Transfer, ...],
               seeds: tuple[int, ...], device: torch.device, commit: str, train_missing: bool = True) -> dict:
    """SHOT score of every single-method model on target train, per-run weights and their median.

    Missing single-method checkpoints are trained first (train_tuned_model, same folder and settings as
    run_hp_soup_experiment.py). Target train is read through load_unlabeled, i.e. windows only.
    """
    rows, per_run = [], []
    for transfer in transfers:
        target_x = load_unlabeled(transfer.family, transfer.target)
        for seed in seeds:
            scores = []
            for method in METHODS:
                folder = single_model_dir(results_root, criterion, method, transfer, seed)
                if not (folder / "model_last.pt").is_file():
                    if not train_missing:
                        raise FileNotFoundError(f"C2: missing single-method checkpoint {folder} (not trained in a "
                                                "smoke test with --epochs)")
                    print(f"C2: no {method} checkpoint for seed {seed} {transfer.name}, training it first", flush=True)
                    train_tuned_model(transfer, seed, method, selection[method], results_root, device, commit,
                                      overwrite=False, criterion=criterion)
                model = load_source_only_model(transfer, source_only_checkpoint(transfer, seed)).to(device)
                state = torch.load(folder / "model_last.pt", map_location="cpu", weights_only=True)
                model.load_state_dict(state, strict=True)
                _, logits = features_and_logits(model, target_x["train"], device)
                score = information_maximization(logits)
                scores.append(score["im_score"])
                rows.append({"transfer": transfer.name, "seed": seed, "method": method, **score,
                             "checkpoint_sha256": sha256(folder / "model_last.pt")})
            weights = normalize_scores(scores)
            per_run.append(weights)
            for row, weight in zip(rows[-3:], weights):
                row["run_weight"] = weight
    return {"weights": aggregate_weights(per_run), "rows": rows}


def load_or_compute_c2(experiment_root: Path, results_root: Path, criterion: str, selection: dict,
                       scope: tuple[tuple[Transfer, ...], tuple[int, ...]], device: torch.device, commit: str,
                       recompute: bool, train_missing: bool = True) -> list[float]:
    path = experiment_root / "c2_weights.json"
    if path.is_file() and not recompute:
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["ingredient_hyperparameters"] != selection:
            raise ValueError(f"{path} was computed for other hyperparameters; rerun with --recompute-c2")
        print(f"C2 weights from {path}: {stored['weights']}", flush=True)
        return stored["weights"]
    transfers, seeds = scope
    result = c2_weights(results_root, criterion, selection, transfers, seeds, device, commit, train_missing)
    experiment_root.mkdir(parents=True, exist_ok=True)
    with (experiment_root / "c2_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    write_json(path, {
        "weights": result["weights"], "order": list(METHODS),
        "score": "information maximization on target train (SHOT): H(mean p) - mean H(p), eval mode, no labels",
        "per_run_weights": "w_m = s_m / sum(s) per (transfer, seed); final = median per method, normalized",
        "transfers": [t.name for t in transfers], "seeds": list(seeds),
        "ingredient_hyperparameters": selection, "single_models": f"results/{tuned_root_name(criterion)}/<method>",
        **environment(device), "repository_commit": commit, "finished_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(f"C2 weights: {result['weights']} (table: {experiment_root / 'c2_scores.csv'})", flush=True)
    return result["weights"]


def soup_criteria(run_dir: Path, transfer: Transfer, seed: int, dev_seed: int, device: torch.device,
                  commit: str) -> None:
    """Label-free criteria of a finished soup: DEV risk, source-val cross-entropy, SHOT score on target train."""
    path = run_dir / "criteria.json"
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if path.is_file() and json.loads(path.read_text(encoding="utf-8")).get("run_finished_utc") == config["finished_utc"]:
        return
    model = load_source_only_model(transfer, source_only_checkpoint(transfer, seed)).to(device)
    model.load_state_dict(torch.load(run_dir / "model_last.pt", map_location="cpu", weights_only=True), strict=True)
    source_x, source_y, _ = load_labeled(transfer.family, transfer.source)
    target_x = load_unlabeled(transfer.family, transfer.target)
    features, logits = {}, {}
    for name, x in (("source_train", source_x["train"]), ("source_val", source_x["val"]),
                    ("target_train", target_x["train"])):
        features[name], logits[name] = features_and_logits(model, x, device)
    source_val_ce = per_window_ce(logits["source_val"], source_y["val"])
    try:
        dev, _ = dev_with_raw(features["source_train"], features["target_train"], features["source_val"],
                              source_val_ce, dev_seed)
        dev_error = ""
    except Exception as error:  # DEV trains an auxiliary classifier; its failure must not cost the run
        dev, dev_error = {"dev_risk": float("nan")}, repr(error)
    write_json(path, {
        "transfer": transfer.name, "seed": seed, "ingredient_weights": config["ingredient_weights"],
        "merging_frequency": config["merging_frequency"],
        "src_ce": float(source_val_ce.mean()), **dev, "dev_seed": dev_seed, "dev_error": dev_error,
        **information_maximization(logits["target_train"]),
        "nonfinite_outputs": not all(np.isfinite(v).all() for v in logits.values()),
        "target_labels_used": False, "repository_commit": commit, "run_finished_utc": config["finished_utc"],
    })


def run(args: argparse.Namespace) -> None:
    transfers = tuple(t for t in CROSS_DATASET_TRANSFERS if t.name in args.transfers)
    seeds = tuple(args.seeds)
    device = torch.device(args.device)
    if args.epochs is not None:
        runs.BASELINE["epochs"] = args.epochs  # smoke test only; recorded in every config.json via BASELINE
    selection = select_hyperparameters(args.criteria, args.selection_criterion)
    parameters = method_parameters(selection)
    commit = clean_commit()
    results_root = check_output_dir(args.results_dir)
    experiment_root = results_root / (args.output_name or weighted_root_name(args.selection_criterion))
    dev_seed = int(load_config(SEARCH_CONFIG)["dev"]["seed"])

    points: dict[str, list[float]] = {}
    if args.weights in ("grid", "both"):
        points.update({weight_label(sixths_to_weights(p)): sixths_to_weights(p) for p in weight_grid()})
    if args.weights in ("c2", "both"):
        scope = (CROSS_DATASET_TRANSFERS, SEEDS) if args.c2_scope == "all" else (transfers, seeds)
        w = load_or_compute_c2(experiment_root, results_root, args.selection_criterion, selection, scope, device,
                               commit, args.recompute_c2, train_missing=args.epochs is None)
        if args.c2_only:
            return
        label = weight_label(w)
        if label in points:
            print(f"C2 weights equal grid point {label}; it is run once", flush=True)
        points.setdefault(label, w)
    write_json(experiment_root / "plan.json", {
        "selection_criterion": args.selection_criterion, "ingredient_hyperparameters": selection,
        "weight_points": points, "order": list(METHODS), "merging_frequencies": list(args.merge_frequency),
        "transfers": [t.name for t in transfers], "seeds": list(seeds), "epochs": runs.BASELINE["epochs"],
        "repository_commit": commit,
    })
    total = len(points) * len(args.merge_frequency) * len(transfers) * len(seeds)
    print(f"{total} soup runs: {len(points)} weight points x {len(args.merge_frequency)} frequencies x "
          f"{len(transfers)} transfers x {len(seeds)} seeds -> {experiment_root}", flush=True)

    done = 0
    for seed in seeds:
        for transfer in transfers:
            for label, weights in points.items():
                for frequency in args.merge_frequency:
                    run_iterative_soup_one(transfer, seed, weights, experiment_root / label, device, args.overwrite,
                                           frequency, parameters)
                    soup_criteria(experiment_root / label / VARIANT[frequency] / f"seed_{seed}" / transfer.name,
                                  transfer, seed, dev_seed, device, commit)
                    done += 1
                    print(f"--- {done}/{total} soup runs finished", flush=True)

    if clean_commit() != commit:
        raise RuntimeError("The code commit changed while the weighted soup runs were running")
    if not args.no_tables:
        compile_tables(experiment_root, results_root, args.selection_criterion)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("test", "full"), default="test",
                        help="test: 2 transfers x 2 seeds; full: 6 cross-dataset transfers x 5 seeds")
    parser.add_argument("--transfers", nargs="+", choices=[t.name for t in CROSS_DATASET_TRANSFERS],
                        help="overrides the transfers of the stage")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, help="overrides the seeds of the stage")
    parser.add_argument("--weights", choices=("grid", "c2", "both"), default="both",
                        help="grid: 10 points incl. uniform (C3); c2: the label-free composition; both (default)")
    parser.add_argument("--merge-frequency", nargs="+", choices=FREQUENCIES, default=list(FREQUENCIES))
    parser.add_argument("--c2-scope", choices=("all", "stage"), default="all",
                        help="(transfer, seed) pairs the C2 weights are computed from: all 6 x 5 (default) "
                             "or only those of this run")
    parser.add_argument("--recompute-c2", action="store_true", help="ignore an existing c2_weights.json")
    parser.add_argument("--c2-only", action="store_true", help="only compute and store the C2 weights, no soup runs")
    parser.add_argument("--selection-criterion", choices=tuple(SELECTION_CRITERIA), default="dev_risk",
                        help="which search selection gives the branch hyperparameters (default dev_risk: 73/33/13)")
    parser.add_argument("--criteria", type=Path, default=DEFAULT_CRITERIA)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-name", help="folder below --results-dir; default weighted_soup_<criterion>")
    parser.add_argument("--epochs", type=int, help="smoke test only: fewer epochs than the 30 of all runs")
    parser.add_argument("--no-tables", action="store_true", help="skip make_weighted_soup_tables.py at the end")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--overwrite", action="store_true", help="retrain soup runs that are already finished")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is not available")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")
    if args.c2_only and args.weights == "grid":
        parser.error("--c2-only needs --weights c2 or both")
    if args.epochs is not None and args.output_name is None:
        parser.error("--epochs is for smoke tests; give an --output-name so that the real result folder stays clean")
    args.transfers = args.transfers or (list(TEST_TRANSFERS) if args.stage == "test"
                                        else [t.name for t in CROSS_DATASET_TRANSFERS])
    args.seeds = args.seeds or (list(TEST_SEEDS) if args.stage == "test" else list(SEEDS))
    run(args)


if __name__ == "__main__":
    main()
