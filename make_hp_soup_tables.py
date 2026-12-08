"""Score the tuned models and soups, then write comparable T9 CSV tables.

--tuned-dir names the result folder below --results-dir: hp_tuned (SRC-CE selection, default)
or e.g. hp_tuned_dev_risk. The tables go to results/<tuned-dir>/tables/ (results/hp_tuned/tables/,
results/hp_tuned_dev_risk/tables/), never to results/tables/: make_figures.py merges every
T*_runs_all_splits.csv there, and a T9 table would cut its section of the previous variant down to
these six transfers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from make_results_tables import write_csv
from src.training.experiments import Transfer
from src.training.train_transfer import ROOT
from src.training.utils import SEED
from uda.data import check_output_dir, load_label_map
from uda.evaluation import (
    METRICS,
    SPLITS,
    per_class_f1_and_confusion,
    score_baseline,
    score_run,
    true_labels,
)
from uda.runs import SEEDS, source_only_dir

DEFAULT_TUNED_DIR = "hp_tuned"
TUNED_VARIANTS = ("deep_coral", "dann", "dsan", "soup_final", "iterative_soup", "iterative_soup_minibatch")


def variants(tuned_dir: str = DEFAULT_TUNED_DIR) -> tuple[str, ...]:
    return ("baseline", *(f"{tuned_dir}/{name}" for name in TUNED_VARIANTS))


def family_suffix(transfers) -> str:
    """'' for the cross-dataset transfers (the selection), else '_<families>', e.g. '_cross_age_cross_gender'.

    The hyperparameters are selected on the six cross-dataset transfers; runs of the other families with the
    same selection get their own selection file and tables, so the cross-dataset ones are never overwritten.
    """
    families = sorted({transfer.family for transfer in transfers})
    return "" if families == ["cross_dataset"] else "_" + "_".join(families)


def tables_dir(results_root: Path, tuned_dir: str = DEFAULT_TUNED_DIR, transfers=None) -> Path:
    """results/<tuned_dir>/tables for every selection, kept out of results/tables (see the module docstring).
    Transfers of other families than cross_dataset go to results/<tuned_dir>/tables_<families>/."""
    return results_root / tuned_dir / ("tables" + (family_suffix(transfers) if transfers else ""))


def run_dir(results_root: Path, variant: str, transfer: Transfer, seed: int) -> Path:
    if variant == "baseline":
        return source_only_dir(transfer, seed)
    return results_root / variant / f"seed_{seed}" / transfer.name


def summary_rows(scores: dict, transfers: tuple[Transfer, ...], seeds: tuple[int, ...],
                 tuned_dir: str = DEFAULT_TUNED_DIR) -> list[list]:
    scopes = [("transfer", transfer.family, transfer.name, [transfer.name]) for transfer in transfers]
    for family in sorted({transfer.family for transfer in transfers}):
        scopes.append(("group", family, family, [t.name for t in transfers if t.family == family]))
    rows = []
    for kind, family, name, members in scopes:
        for variant in variants(tuned_dir):
            row = [kind, family, name, variant, len(members), len(seeds)]
            for metric in ("weighted_f1", "macro_f1", "accuracy", "balanced_accuracy"):
                per_seed = [
                    np.mean([scores[member, seed, variant]["target_test"][metric] for member in members])
                    for seed in seeds
                ]
                row.extend([
                    f"{np.mean(per_seed):.6f}",
                    f"{np.std(per_seed, ddof=1):.6f}" if len(per_seed) > 1 else "",
                ])
            rows.append(row)
    return rows


def compile_results(results_root: Path, transfers: tuple[Transfer, ...], seeds: tuple[int, ...],
                    tuned_dir: str = DEFAULT_TUNED_DIR) -> None:
    if not tuned_dir or Path(tuned_dir).name != tuned_dir:
        raise ValueError(f"--tuned-dir must be a single folder name below the results folder: {tuned_dir!r}")
    variant_names = variants(tuned_dir)
    tables = check_output_dir(tables_dir(results_root, tuned_dir, transfers))
    tables.mkdir(parents=True, exist_ok=True)
    missing = [
        str(run_dir(results_root, variant, transfer, seed))
        for transfer in transfers for seed in seeds for variant in variant_names
        if variant != "baseline" and not (run_dir(results_root, variant, transfer, seed) / "config.json").is_file()
    ]
    if missing:
        raise SystemExit("Missing tuned runs, no tables written:\n" + "\n".join(missing))

    scores, all_splits, per_class, confusion, costs = {}, [], [], [], []
    for transfer in transfers:
        labels = true_labels(transfer)
        class_names = [name for name, _ in sorted(load_label_map(transfer).items(), key=lambda item: item[1])]
        for seed in seeds:
            for variant in variant_names:
                directory = run_dir(results_root, variant, transfer, seed)
                supplied = variant == "baseline" and seed == SEED
                result = score_baseline(transfer, labels) if supplied else score_run(directory, transfer, labels)
                scores[transfer.name, seed, variant] = result
                config_path = directory / "config.json"
                config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
                device = config.get("device", "supplied checkpoint")
                head = [transfer.family, transfer.name, seed, variant]
                all_splits.extend([
                    [*head, device, split, result[split]["n_windows"],
                     *(f"{result[split][metric]:.6f}" for metric in METRICS)]
                    for split in SPLITS
                ])
                with np.load(directory / "predictions" / "target_test.npz") as stored:
                    f1, matrix = per_class_f1_and_confusion(
                        labels["target_test"], stored["y_pred"], len(class_names),
                    )
                for index, class_name in enumerate(class_names):
                    per_class.append([
                        *head, index, class_name, int(matrix[index].sum()), f"{f1[index]:.6f}",
                    ])
                    confusion.extend([
                        [*head, index, class_name, predicted_index, predicted_name,
                         int(matrix[index, predicted_index])]
                        for predicted_index, predicted_name in enumerate(class_names)
                    ])
                costs.append([*head, device, config.get("train_seconds", "")])

    key = ["family", "transfer", "seed", "variant"]
    write_csv(
        tables / "T9_runs_all_splits.csv",
        [*key, "device", "split", "n_windows", *METRICS],
        all_splits,
    )
    write_csv(
        tables / "T9_summary_target_test.csv",
        ["scope", "family", "name", "variant", "n_transfers", "n_seeds",
         *(f"{metric}_{stat}" for metric in ("weighted_f1", "macro_f1", "accuracy", "balanced_accuracy")
           for stat in ("mean", "sd"))],
        summary_rows(scores, transfers, seeds, tuned_dir),
    )
    write_csv(
        tables / "T9_per_class_f1_target_test.csv",
        [*key, "class_index", "class_name", "support", "f1"],
        per_class,
    )
    write_csv(
        tables / "T9_confusion_target_test.csv",
        [*key, "true_index", "true_name", "predicted_index", "predicted_name", "count"],
        confusion,
    )
    write_csv(tables / "T9_costs_per_run.csv", [*key, "device", "train_seconds"], costs)
    per_variant = []
    for variant in variant_names:
        seconds = [
            float(row[-1]) for row in costs
            if row[3] == variant and row[-1] not in ("", None)
        ]
        per_variant.append([
            variant, len(seconds), f"{sum(seconds):.1f}", f"{sum(seconds) / 60:.1f}",
        ])
    write_csv(
        tables / "T9_costs_per_variant.csv",
        ["variant", "runs_with_duration", "total_seconds", "total_minutes"],
        per_variant,
    )
    print(f"Wrote T9 comparison tables to {tables}", flush=True)


def main() -> None:
    from src.training.experiments import TRANSFERS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--transfers", nargs="+", choices=[t.name for t in TRANSFERS],
                        default=[t.name for t in TRANSFERS if t.family == "cross_dataset"])
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--tuned-dir", default=DEFAULT_TUNED_DIR,
                        help="result folder below --results-dir, e.g. hp_tuned_dev_risk (default: hp_tuned)")
    args = parser.parse_args()
    transfers = tuple(t for t in TRANSFERS if t.name in args.transfers)
    compile_results(args.results_dir, transfers, tuple(args.seeds), args.tuned_dir)


if __name__ == "__main__":
    main()
