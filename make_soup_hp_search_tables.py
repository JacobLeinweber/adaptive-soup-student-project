"""Tables of the soup hyperparameter search (run_soup_hp_search.py): label-free selection, then report.

Step 1, label-free (no target labels), as make_weighted_soup_tables.py: per merging frequency and criterion
(dev_risk, src_ce, im_score) the seed mean per transfer ranks the combinations, the highest mean reciprocal
rank over the transfers is the most stable combination. Only (transfer, seed) pairs that every combination
finished are used, i.e. the search runs (seed 52); the extra seeds of the final stage do not enter the choice.
    tables/criteria_runs.csv   one row per soup run with weights, factors and label-free criteria
    tables/selection.csv       MRR and worst reciprocal rank of every combination, per frequency and criterion
    tables/selection.json      chosen combination per frequency and criterion

Step 2, report only (reads target labels after the selection is fixed; never feed these back into a choice):
    tables/report_runs_all_splits.csv        every soup run on the four splits
    tables/report_combinations_target_test.csv  weighted F1 on target test per combination and transfer (search)
    tables/report_mrr_target_test.csv        fixed rows Source Only, Deep CORAL, DANN, DSAN, uniform soup with the
                                             DEV hyperparameters (reference) and the soup chosen by DEV, on the
                                             (transfer, seed) pairs both soups finished; seed mean/SD and MRR

Example:
    python make_soup_hp_search_tables.py --root results/soup_hp_search_dev_risk
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from make_weighted_soup_tables import (
    MAIN_SELECTION,
    SINGLE_METHODS,
    VARIANTS,
    complete_pairs,
    find_runs,
    label_free_selection,
    summary_rows,
    write_csv,
)
from src.training.train_transfer import ROOT
from src.training.utils import SEED
from uda.data import check_output_dir, get_transfer
from uda.evaluation import METRICS, SPLITS, score_baseline, score_run, true_labels
from uda.runs import source_only_dir
from uda.soup_hp import REFERENCE_LABEL


def combination_info(experiment_root: Path) -> dict[str, dict]:
    """label -> combination entry of the plan_<frequency>.json files (weights, factors)."""
    info = {}
    for path in sorted(experiment_root.glob("plan_*.json")):
        info.update(json.loads(path.read_text(encoding="utf-8"))["combinations"])
    return info


def compile_tables(experiment_root: Path, results_root: Path, hp_criterion: str = "dev_risk") -> None:
    experiment_root = Path(experiment_root)
    tables = check_output_dir(experiment_root / "tables")
    tables.mkdir(parents=True, exist_ok=True)
    runs = find_runs(experiment_root)
    if not runs:
        raise SystemExit(f"No finished soup runs with criteria.json below {experiment_root}")
    info = combination_info(experiment_root)

    def describe(label: str) -> dict:
        entry = info.get(label, {})
        return {"weight_label": entry.get("weight_label", ""),
                "weights": ";".join(f"{w:.6f}" for w in entry.get("weights", [])),
                "lr_factor": entry.get("lr_factor", ""), "alignment_factor": entry.get("alignment_factor", "")}

    # Step 1: label-free.
    write_csv(tables / "criteria_runs.csv", [
        {"label": r["label"], **describe(r["label"]), "frequency": r["frequency"], "transfer": r["transfer"],
         "seed": r["seed"],
         **{c: r["criteria"].get(c, "") for c in ("dev_risk", "src_ce", "im_score", "mean_entropy",
                                                    "entropy_of_mean", "nonfinite_outputs")}}
        for r in runs])
    selection_rows, chosen = label_free_selection(runs)
    write_csv(tables / "selection.csv", [{**row, **describe(row["label"])} for row in selection_rows])
    (tables / "selection.json").write_text(json.dumps({
        "chosen": chosen, "main_criterion": MAIN_SELECTION,
        "rule": "per transfer the seed mean of the criterion ranks the combinations; highest mean reciprocal "
                "rank over transfers wins (ties: higher worst reciprocal rank, then label)",
        "pairs": "only (transfer, seed) pairs every combination finished", "target_labels_used": False},
        indent=2), encoding="utf-8")

    # Step 2: report with target labels.
    tuned = results_root / f"hp_tuned_{hp_criterion}" if hp_criterion != "src_ce" else results_root / "hp_tuned"
    labels_cache, scores, report = {}, {}, []
    for r in runs:
        transfer = get_transfer(r["transfer"])
        labels = labels_cache.setdefault(transfer.name, true_labels(transfer))
        result = score_run(r["dir"], transfer, labels)
        scores[r["frequency"], r["label"], r["transfer"], r["seed"]] = result
        report.extend({"label": r["label"], "frequency": r["frequency"], "transfer": r["transfer"], "seed": r["seed"],
                       "split": split, **{m: result[split][m] for m in METRICS}} for split in SPLITS)
    write_csv(tables / "report_runs_all_splits.csv", report)

    for transfer_name, seed in sorted({(r["transfer"], r["seed"]) for r in runs}):
        transfer = get_transfer(transfer_name)
        labels = labels_cache[transfer_name]
        scores["baseline", transfer_name, seed] = (score_baseline(transfer, labels) if seed == SEED else
                                                   score_run(source_only_dir(transfer, seed), transfer, labels))
        for method in SINGLE_METHODS:
            folder = tuned / method / f"seed_{seed}" / transfer_name
            if (folder / "config.json").is_file():
                scores[method, transfer_name, seed] = score_run(folder, transfer, labels)

    combination_rows, mrr_rows = [], []
    for frequency in VARIANTS:
        labels, pairs = complete_pairs(runs, frequency)
        if not pairs:
            continue
        pick = chosen[frequency][MAIN_SELECTION]
        for label in labels:
            for t in sorted({t for t, _ in pairs}):
                values = [scores[frequency, label, t, s]["target_test"]["weighted_f1"] for tt, s in pairs if tt == t]
                combination_rows.append({"frequency": frequency, "label": label, **describe(label), "transfer": t,
                                         "seeds": len(values), "weighted_f1_mean": float(np.mean(values)),
                                         "weighted_f1_sd": float(np.std(values, ddof=1)) if len(values) > 1 else "",
                                         f"chosen_by_{MAIN_SELECTION}": label == pick})
        have = {(r["label"], r["transfer"], r["seed"]) for r in runs if r["frequency"] == frequency}
        both = sorted({(t, s) for (_, t, s) in have
                       if (pick, t, s) in have and (REFERENCE_LABEL, t, s) in have})
        rows_by_name = {"Source Only": lambda t, s: ("baseline", t, s)}
        rows_by_name.update({name: (lambda m: lambda t, s: (m, t, s))(m) for m, name in SINGLE_METHODS.items()})
        rows_by_name[f"Uniform soup, DEV HPs ({REFERENCE_LABEL})"] = \
            lambda t, s, f=frequency: (f, REFERENCE_LABEL, t, s)
        if pick != REFERENCE_LABEL:
            rows_by_name[f"Soup chosen by {MAIN_SELECTION} ({pick})"] = lambda t, s, f=frequency, l=pick: (f, l, t, s)
        mrr_rows.extend(summary_rows(scores, rows_by_name, both, frequency))
    write_csv(tables / "report_combinations_target_test.csv", combination_rows)
    write_csv(tables / "report_mrr_target_test.csv", mrr_rows)
    print(f"tables written to {tables}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT / "results" / "soup_hp_search_dev_risk",
                        help="folder written by run_soup_hp_search.py")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results",
                        help="where results/hp_tuned_<criterion> (single models) and the source-only runs are")
    parser.add_argument("--hp-criterion", default="dev_risk", help="selection of the single-model rows")
    args = parser.parse_args()
    compile_tables(args.root, args.results_dir, args.hp_criterion)


if __name__ == "__main__":
    main()
