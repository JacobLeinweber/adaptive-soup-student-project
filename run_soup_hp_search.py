"""Hyperparameter search of the weighted iterative soup: joint grid over composition w and training HPs.

Why joint: in the iterative soup w scales the step of each method and overlaps with its learning rate and
alignment weight, so a w chosen under the DEV hyperparameters need not stay good once they change (see
uda/soup_hp.py). A few weight points are therefore searched together with a small HP grid.

Grid (defaults, see uda/soup_hp.py): weight points x learning-rate factor {0.5, 1, 2} x alignment-weight factor
{0.5, 1, 2} on the DEV selection 73 / 33 / 13; source CE weight fixed. With 3 weight points: 27 combinations.

Weight points (--weights, order deep_coral, dann, dsan):
    uniform   (1/3, 1/3, 1/3)
    c2        the C2 weights stored by run_weighted_soup.py (<weight source>/c2_weights.json)
    best      the grid point chosen label-free by DEV in run_weighted_soup.py for the merging frequency of this
              search (<weight source>/tables/selection.json); run make_weighted_soup_tables.py first
    w_a-b-c   a grid point in sixths, e.g. w_3-2-1
Points that end up equal are run once.

Stages (one merging frequency per call, --merge-frequency):
    --stage test     every combination on PAMAP2_to_RealWorld and MHEALTH_to_PAMAP2, seed 52
    --stage search   every combination on the six cross-dataset transfers, seed 52 (as the T10 search);
                     runs of the test stage are reused
    --stage final    the combination chosen label-free from the search (DEV, MRR over transfers) and the
                     reference (uniform soup, DEV hyperparameters) with the other four seeds
    --stage other    the combination chosen in the search, all 5 seeds, on transfers of the other families
                     (--transfers, cross_gender / cross_age); no new selection there, no tables (the
                     selection and its tables stay those of the cross-dataset search)
Every soup run stores its label-free criteria (criteria.json, as run_weighted_soup.py). The selection and the
report tables are written by make_soup_hp_search_tables.py (only that script reads target labels).

Examples:
    python run_soup_hp_search.py --stage test --merge-frequency minibatch --device cuda
    python run_soup_hp_search.py --stage search --merge-frequency minibatch --device cuda
    python run_soup_hp_search.py --stage final --merge-frequency minibatch --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from make_soup_hp_search_tables import compile_tables
from run_hp_soup_experiment import (
    CROSS_DATASET_TRANSFERS,
    DEFAULT_CRITERIA,
    SELECTION_CRITERIA,
    method_parameters,
    select_hyperparameters,
)
from run_iterative_soup import run_iterative_soup_one
from run_weighted_soup import FREQUENCIES, SEARCH_CONFIG, TEST_TRANSFERS, VARIANT, soup_criteria, weighted_root_name
from src.training.experiments import TRANSFERS
from src.training.train_transfer import ROOT
from src.training.utils import SEED, write_json
from uda import runs
from uda.composition import METHODS, UNIFORM_LABEL, sixths_to_weights, weight_grid, weight_label
from uda.data import check_output_dir
from uda.hp_search import load_config
from uda.runs import SEEDS, clean_commit
from uda.soup_hp import (
    DEFAULT_ALIGNMENT_FACTORS,
    DEFAULT_LR_FACTORS,
    REFERENCE_LABEL,
    combinations,
)


def search_root_name(criterion: str) -> str:
    return f"soup_hp_search_{criterion}"


def resolve_weight_points(tokens: list[str], weight_source: Path, frequency: str) -> dict[str, list[float]]:
    """Weight label -> weights for the tokens uniform, c2, best and w_a-b-c."""
    grid = {weight_label(sixths_to_weights(p)): sixths_to_weights(p) for p in weight_grid()}
    points: dict[str, list[float]] = {}
    for token in tokens:
        if token == "uniform":
            label = UNIFORM_LABEL
            weights = grid[label]
        elif token == "c2":
            path = weight_source / "c2_weights.json"
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing; run run_weighted_soup.py --c2-only first")
            weights = json.loads(path.read_text(encoding="utf-8"))["weights"]
            label = weight_label(weights)
        elif token == "best":
            path = weight_source / "tables" / "selection.json"
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing; run make_weighted_soup_tables.py first")
            label = json.loads(path.read_text(encoding="utf-8"))["chosen"][frequency]["dev_risk"]
            if label.startswith("w_c2_"):
                weights = json.loads((weight_source / "c2_weights.json").read_text(encoding="utf-8"))["weights"]
            else:
                weights = grid[label]
            print(f"best weight point of {path} for {frequency} (DEV): {label}", flush=True)
        elif token in grid:
            label, weights = token, grid[token]
        else:
            raise ValueError(f"Unknown weight point {token!r}; use uniform, c2, best or a grid label like w_3-2-1")
        if label in points:
            print(f"weight point {token} = {label} is already in the grid; run once", flush=True)
        points.setdefault(label, [float(w) for w in weights])
    return points


def run(args: argparse.Namespace) -> None:
    frequency = args.merge_frequency
    device = torch.device(args.device)
    if args.epochs is not None:
        runs.BASELINE["epochs"] = args.epochs  # smoke test only; recorded in every config.json via BASELINE
    selection = select_hyperparameters(args.criteria, args.selection_criterion)
    base = method_parameters(selection)
    commit = clean_commit()
    results_root = check_output_dir(args.results_dir)
    experiment_root = results_root / (args.output_name or search_root_name(args.selection_criterion))
    weight_source = args.weight_source or results_root / weighted_root_name(args.selection_criterion)
    dev_seed = int(load_config(SEARCH_CONFIG)["dev"]["seed"])

    points = resolve_weight_points(args.weights, weight_source, frequency)
    grid = combinations(points, base, args.lr_factors, args.alignment_factors)
    plan_path = experiment_root / f"plan_{frequency}.json"
    if plan_path.is_file():
        stored = json.loads(plan_path.read_text(encoding="utf-8"))
        if stored["combinations"] != grid:
            raise ValueError(f"{plan_path} holds another grid; use another --output-name or remove the folder")
    if args.stage == "other":
        chosen_path = experiment_root / "tables" / "selection.json"
        if not chosen_path.is_file():
            raise FileNotFoundError(f"{chosen_path} is missing; run the search stage and its tables first")
        chosen = json.loads(chosen_path.read_text(encoding="utf-8"))["chosen"][frequency][args.final_criterion]
        todo = {chosen: grid[chosen]}
        transfers = tuple(t for t in TRANSFERS if t.name in args.transfers)
        seeds = tuple(SEEDS)
        args.no_tables = True
        print(f"other transfers: {chosen} (chosen by {args.final_criterion} on the cross-dataset search)", flush=True)
    elif args.stage == "final":
        chosen_path = experiment_root / "tables" / "selection.json"
        if not chosen_path.is_file():
            raise FileNotFoundError(f"{chosen_path} is missing; run the search stage and its tables first")
        chosen = json.loads(chosen_path.read_text(encoding="utf-8"))["chosen"][frequency][args.final_criterion]
        todo = {label: grid[label] for label in dict.fromkeys([chosen, REFERENCE_LABEL])}
        transfers = CROSS_DATASET_TRANSFERS
        seeds = tuple(s for s in SEEDS if s != SEED)
        print(f"final stage: {chosen} (chosen by {args.final_criterion}) and {REFERENCE_LABEL}", flush=True)
    else:
        if REFERENCE_LABEL not in grid:
            raise ValueError("The grid must contain the reference (weight point uniform with factors 1 and 1)")
        todo = grid
        names = TEST_TRANSFERS if args.stage == "test" else [t.name for t in CROSS_DATASET_TRANSFERS]
        transfers = tuple(t for t in CROSS_DATASET_TRANSFERS if t.name in names)
        seeds = (SEED,)
        write_json(plan_path, {
            "selection_criterion": args.selection_criterion, "ingredient_hyperparameters": selection,
            "merging_frequency": frequency, "weight_points": points, "order": list(METHODS),
            "lr_factors": list(args.lr_factors), "alignment_factors": list(args.alignment_factors),
            "combinations": grid, "reference": REFERENCE_LABEL, "epochs": runs.BASELINE["epochs"],
            "repository_commit": commit,
        })

    total = len(todo) * len(transfers) * len(seeds)
    print(f"{total} soup runs ({frequency}): {len(todo)} combinations x {len(transfers)} transfers x "
          f"{len(seeds)} seeds -> {experiment_root}", flush=True)
    done = 0
    for seed in seeds:
        for transfer in transfers:
            for label, combination in todo.items():
                run_iterative_soup_one(transfer, seed, combination["weights"], experiment_root / label, device,
                                       args.overwrite, frequency, combination["hyperparameters"])
                soup_criteria(experiment_root / label / VARIANT[frequency] / f"seed_{seed}" / transfer.name,
                              transfer, seed, dev_seed, device, commit)
                done += 1
                print(f"--- {done}/{total} soup runs finished", flush=True)

    if clean_commit() != commit:
        raise RuntimeError("The code commit changed while the soup runs were running")
    if not args.no_tables:
        compile_tables(experiment_root, results_root, args.selection_criterion)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("test", "search", "final", "other"), default="test")
    parser.add_argument("--transfers", nargs="+",
                        choices=[t.name for t in TRANSFERS if t.family != "cross_dataset"],
                        default=[t.name for t in TRANSFERS if t.family != "cross_dataset"],
                        help="--stage other only: transfers of the other families (default: all six)")
    parser.add_argument("--merge-frequency", choices=FREQUENCIES, required=True)
    parser.add_argument("--weights", nargs="+", default=["uniform", "c2", "best"],
                        help="weight points: uniform, c2, best, or grid labels like w_3-2-1 (default: uniform c2 best)")
    parser.add_argument("--lr-factors", type=float, nargs="+", default=list(DEFAULT_LR_FACTORS))
    parser.add_argument("--alignment-factors", type=float, nargs="+", default=list(DEFAULT_ALIGNMENT_FACTORS))
    parser.add_argument("--final-criterion", choices=("dev_risk", "src_ce", "im_score"), default="dev_risk",
                        help="label-free criterion whose choice the final stage runs (default dev_risk)")
    parser.add_argument("--weight-source", type=Path,
                        help="folder of run_weighted_soup.py; default results/weighted_soup_<criterion>")
    parser.add_argument("--selection-criterion", choices=tuple(SELECTION_CRITERIA), default="dev_risk",
                        help="which search selection gives the base hyperparameters (default dev_risk: 73/33/13)")
    parser.add_argument("--criteria", type=Path, default=DEFAULT_CRITERIA)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-name", help="folder below --results-dir; default soup_hp_search_<criterion>")
    parser.add_argument("--epochs", type=int, help="smoke test only: fewer epochs than the 30 of all runs")
    parser.add_argument("--no-tables", action="store_true", help="skip make_soup_hp_search_tables.py at the end")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--overwrite", action="store_true", help="retrain soup runs that are already finished")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is not available")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")
    if args.epochs is not None and args.output_name is None:
        parser.error("--epochs is for smoke tests; give an --output-name so that the real result folder stays clean")
    if 1.0 not in args.lr_factors or 1.0 not in args.alignment_factors or "uniform" not in args.weights:
        parser.error("the grid must contain the reference: weight point uniform with factor 1 for both HPs")
    run(args)


if __name__ == "__main__":
    main()
