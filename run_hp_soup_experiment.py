"""Run the selected cross-dataset models and compare final, epoch, and mini-batch soups.

The selected hyperparameters minimize the mean of one selection criterion over the six
cross-dataset transfers in results/hp_search/cross_dataset_seed52/criteria.csv:
src_ce (source-validation cross-entropy, default, results/hp_tuned/) or dev_risk
(AdaTime's original DEV risk, results/hp_tuned_dev_risk/).

Example:
    python run_hp_soup_experiment.py --device mps
    python run_hp_soup_experiment.py --device cuda --selection-criterion dev_risk
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from create_method_soup import create_soups
from make_hp_soup_tables import compile_results, family_suffix
from run_iterative_soup import normalize_weights, run_iterative_soup_one
from src.training.experiments import TRANSFERS, Transfer
from src.training.train_transfer import ROOT
from src.training.utils import write_json
from uda.data import (
    check_output_dir,
    load_label_map,
    load_labeled,
    load_source_only_model,
    load_unlabeled,
    sha256,
)
from uda.evaluation import SPLITS, predict
from uda import epoch_eval
from uda.hp_search import Combination, train_run
from uda.runs import (
    BASELINE,
    SEEDS,
    clean_commit,
    environment,
    is_complete,
    source_only_checkpoint,
    write_train_log,
)

METHODS = ("deep_coral", "dann", "dsan")
CROSS_DATASET_TRANSFERS = tuple(transfer for transfer in TRANSFERS if transfer.family == "cross_dataset")
DEFAULT_CRITERIA = ROOT / "results" / "hp_search" / "cross_dataset_seed52" / "criteria.csv"
SELECTION_CRITERIA = {
    "src_ce": "source-validation cross-entropy",
    "dev_risk": "DEV risk (AdaTime's original deep embedded validation)",
}
DEFAULT_SELECTION_CRITERION = "src_ce"
SOUP_WEIGHTS = [1 / 3, 1 / 3, 1 / 3]


def tuned_root_name(criterion: str) -> str:
    """Result folder below results/: hp_tuned for src_ce (T9), hp_tuned_<criterion> otherwise."""
    if criterion not in SELECTION_CRITERIA:
        raise ValueError(f"Unknown selection criterion: {criterion}")
    return "hp_tuned" if criterion == DEFAULT_SELECTION_CRITERION else f"hp_tuned_{criterion}"


def selection_rule(criterion: str) -> str:
    return f"minimize mean {SELECTION_CRITERIA[criterion]} across all six cross-dataset transfers"


def select_hyperparameters(
    criteria_path: Path, criterion: str = DEFAULT_SELECTION_CRITERION,
) -> dict[str, dict[str, float]]:
    """Choose one complete search combination per method by the smallest mean of `criterion`.

    Only combinations with a result for each of the six cross-dataset transfers, finite
    training losses and outputs and a finite mean are ranked; ties go to the lower ID.
    """
    if criterion not in SELECTION_CRITERIA:
        raise ValueError(f"Unknown selection criterion: {criterion}")
    grouped: dict[str, dict[int, list[dict[str, str]]]] = {method: {} for method in METHODS}
    with criteria_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row.get("family") != "cross_dataset" or row.get("method") not in grouped:
                continue
            combination_id = int(row["combination"])
            grouped[row["method"]].setdefault(combination_id, []).append(row)

    expected_transfers = {transfer.name for transfer in CROSS_DATASET_TRANSFERS}
    selected = {}
    for method, combinations in grouped.items():
        ranked = []
        for combination_id, rows in combinations.items():
            if {row["transfer"] for row in rows} != expected_transfers:
                continue
            if any(row["nonfinite_training_loss"].lower() != "false" or row["nonfinite_outputs"].lower() != "false"
                   for row in rows):
                continue
            values = {
                key: {float(row[key]) for row in rows}
                for key in ("learning_rate", "source_ce_weight", "alignment_weight")
            }
            if any(len(value) != 1 for value in values.values()):
                raise ValueError(f"{method} combination {combination_id} has different settings by transfer")
            try:
                mean_value = float(np.mean([float(row[criterion]) for row in rows]))
            except ValueError:
                continue
            if not np.isfinite(mean_value):
                continue
            ranked.append((mean_value, combination_id, values, rows[0]["origin"]))
        if not ranked:
            raise ValueError(f"No complete finite cross-dataset combinations found for {method} in {criteria_path}")
        mean_value, combination_id, values, origin = min(ranked, key=lambda item: (item[0], item[1]))
        selected[method] = {
            "combination": combination_id,
            "origin": origin,
            "selection_metric": f"mean {criterion} over all six cross-dataset transfers (minimize)",
            f"mean_{criterion}": mean_value,
            **{key: next(iter(value)) for key, value in values.items()},
        }
    return selected


def method_parameters(selection: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        method: {
            "learning_rate": values["learning_rate"],
            "source_ce_weight": values["source_ce_weight"],
            "alignment_weight": values["alignment_weight"],
        }
        for method, values in selection.items()
    }


def train_tuned_model(
    transfer: Transfer,
    seed: int,
    method: str,
    parameters: dict[str, float],
    results_root: Path,
    device: torch.device,
    commit: str,
    overwrite: bool,
    criterion: str = DEFAULT_SELECTION_CRITERION,
) -> None:
    out = results_root / tuned_root_name(criterion) / method / f"seed_{seed}" / transfer.name
    checkpoint = source_only_checkpoint(transfer, seed)
    checkpoint_hash = sha256(checkpoint)
    complete = is_complete(out, SPLITS) and (method != "dann" or (out / "discriminator_last.pt").is_file())
    if complete and not overwrite:
        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        same_settings = (
            config.get("selected_combination") == int(parameters["combination"])
            and config.get("learning_rate") == float(parameters["learning_rate"])
            and config.get("source_ce_weight") == float(parameters["source_ce_weight"])
            and config.get("alignment_weight") == float(parameters["alignment_weight"])
            and config.get("transfer") == transfer.name
            and config.get("seed") == seed
            and config.get("init_checkpoint_sha256") == checkpoint_hash
        )
        if same_settings:
            print(f"skip {method} seed {seed} {transfer.name}: finished", flush=True)
            return
        raise ValueError(f"{out} is complete but uses different hyperparameters; rerun with --overwrite")

    (out / "config.json").unlink(missing_ok=True)
    started = datetime.now(timezone.utc)
    label_map = load_label_map(transfer)
    model = load_source_only_model(transfer, checkpoint)
    source_x, source_y, source_meta = load_labeled(transfer.family, transfer.source)
    if source_meta["label_map"] != label_map:
        raise ValueError(f"Source label map does not match the checkpoint: {transfer.name}")
    target_x = load_unlabeled(transfer.family, transfer.target)

    combination = Combination(
        id=int(parameters["combination"]),
        origin=str(parameters["origin"]),
        learning_rate=float(parameters["learning_rate"]),
        source_ce_weight=float(parameters["source_ce_weight"]),
        alignment_weight=float(parameters["alignment_weight"]),
    )
    tic = time.perf_counter()
    history, discriminator = train_run(
        method,
        combination,
        model,
        source_x["train"],
        source_y["train"],
        target_x["train"],
        epochs=BASELINE["epochs"],
        batch_size=BASELINE["batch_size"],
        weight_decay=BASELINE["weight_decay"],
        seed=seed,
        device=device,
        log=lambda line: print(line, flush=True),
    )
    train_seconds = time.perf_counter() - tic

    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, out / "model_last.pt")
    if discriminator is not None:
        torch.save(discriminator.state_dict(), out / "discriminator_last.pt")
    write_train_log(out / "train_log.csv", history)
    for split in SPLITS:
        domain, part = split.split("_")
        x = source_x[part] if domain == "source" else target_x[part]
        np.savez_compressed(out / "predictions" / f"{split}.npz", y_pred=predict(model, x, device))
    if sha256(checkpoint) != checkpoint_hash:
        raise RuntimeError(f"The source-only checkpoint changed: {checkpoint}")
    write_json(out / "config.json", {
        "method": f"{tuned_root_name(criterion)}_{method}",
        "transfer": transfer.name, "family": transfer.family,
        "source": transfer.source, "target": transfer.target, "label_map": label_map, "seed": seed,
        "init_checkpoint": str(checkpoint.relative_to(ROOT)), "init_checkpoint_sha256": checkpoint_hash,
        "search": "hp_search_cross_dataset_seed52",
        "selected_combination": int(parameters["combination"]),
        "combination_origin": parameters["origin"],
        "selection_metric": parameters["selection_metric"],
        f"selection_mean_{criterion}": parameters[f"mean_{criterion}"],
        "learning_rate": combination.learning_rate,
        "source_ce_weight": combination.source_ce_weight,
        "alignment_weight": combination.alignment_weight,
        "optimizer": "Adam (torch.optim.Adam, L2 weight decay)", **BASELINE,
        "target_input": "target train windows only (features.pkl), no labels",
        "model_selection": "last epoch",
        **environment(device), "repository_commit": commit,
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
        "train_seconds": round(train_seconds, 1),
    })
    print(f"saved tuned {method} {seed} {transfer.name} ({train_seconds:.0f}s)", flush=True)


def evaluate_final_soup(
    transfer: Transfer,
    seed: int,
    results_root: Path,
    device: torch.device,
    selection: dict[str, dict[str, float]],
    commit: str,
    overwrite: bool,
    criterion: str = DEFAULT_SELECTION_CRITERION,
) -> None:
    tuned_name = tuned_root_name(criterion)
    out = results_root / tuned_name / "soup_final" / f"seed_{seed}" / transfer.name
    checkpoint = source_only_checkpoint(transfer, seed)
    init_hash = sha256(checkpoint)
    soup_checkpoint = out / "model_last.pt"
    soup_hash = sha256(soup_checkpoint) if soup_checkpoint.is_file() else None
    if is_complete(out, SPLITS) and not overwrite:
        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        if (config.get("ingredient_hyperparameters") == selection
                and config.get("init_checkpoint_sha256") == init_hash
                and config.get("checkpoint_sha256") == soup_hash
                and config.get("transfer") == transfer.name and config.get("seed") == seed):
            return
        raise ValueError(f"{out} is complete but uses a different selection; rerun with --overwrite")
    (out / "config.json").unlink(missing_ok=True)
    label_map = load_label_map(transfer)
    model = load_source_only_model(transfer, checkpoint).to(device)
    state = torch.load(out / "model_last.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    source_x, _, _ = load_labeled(transfer.family, transfer.source)
    target_x = load_unlabeled(transfer.family, transfer.target)

    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        domain, part = split.split("_")
        x = source_x[part] if domain == "source" else target_x[part]
        np.savez_compressed(out / "predictions" / f"{split}.npz", y_pred=predict(model, x, device))
    (out / "train_log.csv").write_text("epoch\n", encoding="utf-8")
    write_json(out / "config.json", {
        "method": "hp_tuned_final_checkpoint_soup",
        "transfer": transfer.name, "family": transfer.family,
        "source": transfer.source, "target": transfer.target, "label_map": label_map, "seed": seed,
        "init_checkpoint": str(checkpoint.relative_to(ROOT)), "init_checkpoint_sha256": init_hash,
        "checkpoint_sha256": sha256(soup_checkpoint),
        "ingredients": [f"{tuned_name}/{method}" for method in METHODS],
        "ingredient_weights": SOUP_WEIGHTS,
        "ingredient_hyperparameters": selection,
        "averaging": "uniform arithmetic mean of the three final predictor state_dicts",
        "merging_frequency": "once, after the final training iteration",
        "target_input": "none",
        **environment(device), "repository_commit": commit,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    })


def run_experiment(
    transfers: tuple[Transfer, ...],
    seeds: tuple[int, ...],
    weights: list[float],
    criteria_path: Path,
    results_root: Path,
    device: torch.device,
    overwrite: bool,
    criterion: str = DEFAULT_SELECTION_CRITERION,
    with_epoch_eval: bool = False,
) -> None:
    selection = select_hyperparameters(criteria_path, criterion)
    parameters = method_parameters(selection)
    commit = clean_commit()
    experiment_root = check_output_dir(results_root)
    tuned_name = tuned_root_name(criterion)
    selection_path = experiment_root / tuned_name / f"selection{family_suffix(transfers)}.json"
    write_json(selection_path, {
        "criteria_file": str(criteria_path.relative_to(ROOT)) if criteria_path.is_relative_to(ROOT) else str(criteria_path),
        "selection_criterion": criterion,
        "selection_rule": selection_rule(criterion),
        "hyperparameters": selection,
        "iterative_soup_weights": weights,
        "seeds": list(seeds),
        "transfers": [transfer.name for transfer in transfers],
    })

    for seed in seeds:
        for transfer in transfers:
            if with_epoch_eval:
                epoch_eval.activate(transfer, device)
            for method in METHODS:
                train_tuned_model(
                    transfer, seed, method, selection[method], experiment_root, device, commit, overwrite,
                    criterion,
                )
            epoch_eval.deactivate()

    create_soups(
        [f"{tuned_name}/{method}" for method in METHODS],
        experiment_root,
        f"{tuned_name}/soup_final",
        seeds,
        transfers,
    )
    for seed in seeds:
        for transfer in transfers:
            soup_checkpoint = experiment_root / tuned_name / "soup_final" / f"seed_{seed}" / transfer.name / "model_last.pt"
            if not soup_checkpoint.is_file():
                raise FileNotFoundError(f"Final soup checkpoint was not created: {soup_checkpoint}")
            evaluate_final_soup(transfer, seed, experiment_root, device, selection, commit, overwrite, criterion)
            if with_epoch_eval:
                epoch_eval.activate(transfer, device)
            for frequency in ("epoch", "minibatch"):
                run_iterative_soup_one(
                    transfer, seed, weights, experiment_root / tuned_name, device, overwrite,
                    frequency, parameters,
                )
            epoch_eval.deactivate()

    compile_results(experiment_root, transfers, seeds, tuned_name)
    if clean_commit() != commit:
        raise RuntimeError("The code commit changed while the hyperparameter soup experiments were running")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transfers", nargs="+", choices=[transfer.name for transfer in TRANSFERS],
                        default=[transfer.name for transfer in CROSS_DATASET_TRANSFERS],
                        help="default: the six cross-dataset transfers the hyperparameters were selected on; other "
                             "families (cross_gender, cross_age) reuse that selection and get their own "
                             "selection_<families>.json and tables_<families>/")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--weights", type=float, nargs=3, default=SOUP_WEIGHTS,
                        help="Relative [deep_coral, dann, dsan] soup weights; default is uniform")
    parser.add_argument("--criteria", type=Path, default=DEFAULT_CRITERIA,
                        help="completed hyperparameter-search criteria.csv")
    parser.add_argument("--selection-criterion", choices=tuple(SELECTION_CRITERIA), default=DEFAULT_SELECTION_CRITERION,
                        help="criteria.csv column whose mean over the six transfers is minimized: src_ce writes to "
                             "results/hp_tuned/ (T9), dev_risk to results/hp_tuned_dev_risk/")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--epoch-eval", action="store_true",
                        help="evaluate every model after every epoch and add the columns of uda/epoch_eval.py to "
                             "train_log.csv (epoch curves); runs that are already finished in --results-dir are "
                             "skipped and keep their logs without these columns")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is not available")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")
    if not args.criteria.is_file():
        parser.error(f"Search results not found: {args.criteria}")
    try:
        weights = normalize_weights(args.weights)
    except ValueError as error:
        parser.error(str(error))

    transfers = tuple(transfer for transfer in TRANSFERS if transfer.name in args.transfers)
    run_experiment(
        transfers, tuple(args.seeds), weights, args.criteria, args.results_dir,
        torch.device(args.device), args.overwrite, args.selection_criterion, args.epoch_eval,
    )


if __name__ == "__main__":
    main()
