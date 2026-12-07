"""Tables of the weighted iterative soup (run_weighted_soup.py): label-free selection, then report.

Step 1, label-free (no target labels): from the criteria.json of every soup run, per merging frequency and
label-free criterion (dev_risk, src_ce, im_score), the seed mean per transfer ranks the weight points and
the mean reciprocal rank over the transfers picks the most stable point (uda.composition.select_most_stable).
    tables/criteria_runs.csv        one row per soup run with its label-free criteria
    tables/selection.csv            MRR and worst reciprocal rank of every point, per frequency and criterion
    tables/selection.json           chosen point per frequency and criterion

Step 2, report only (reads target labels after the selection is fixed; never feed these back into a choice):
    tables/report_runs_all_splits.csv   every soup run on the four splits (accuracy, macro F1, weighted F1)
    tables/report_points_target_test.csv  weighted F1 on target test per point and transfer, mean and SD over seeds
    tables/report_mrr_target_test.csv   fixed rows Source Only, Deep CORAL, DANN, DSAN, uniform soup, C2 soup and
                                        C3 soup (point chosen by DEV): mean/SD over seeds per transfer and MRR

Only (transfer, seed) pairs that every weight point of a frequency finished are used.

Example:
    python make_weighted_soup_tables.py --root results/weighted_soup_dev_risk
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.training.utils import SEED
from src.training.train_transfer import ROOT
from uda.composition import SELECTION_CRITERIA, UNIFORM_LABEL, reciprocal_ranks, select_most_stable
from uda.data import check_output_dir, get_transfer
from uda.evaluation import METRICS, SPLITS, score_baseline, score_run, true_labels
from uda.runs import source_only_dir

VARIANTS = {"epoch": "iterative_soup", "minibatch": "iterative_soup_minibatch"}
SINGLE_METHODS = {"deep_coral": "Deep CORAL", "dann": "DANN", "dsan": "DSAN"}
MAIN_SELECTION = "dev_risk"  # DEV, for comparability with the other group (decision of the last meeting)


def find_runs(experiment_root: Path) -> list[dict]:
    """Every finished soup run below experiment_root/<w_label>/<variant>/seed_<s>/<transfer>/ with criteria.json."""
    found = []
    for path in sorted(experiment_root.glob("w_*/*/seed_*/*/criteria.json")):
        transfer_dir = path.parent
        variant = transfer_dir.parent.parent.name
        frequency = next((f for f, v in VARIANTS.items() if v == variant), None)
        if frequency is None:
            continue
        criteria = json.loads(path.read_text(encoding="utf-8"))
        found.append({"label": transfer_dir.parent.parent.parent.name, "frequency": frequency,
                      "seed": int(transfer_dir.parent.name.removeprefix("seed_")), "transfer": transfer_dir.name,
                      "dir": transfer_dir, "criteria": criteria})
    return found


def complete_pairs(runs: list[dict], frequency: str) -> tuple[list[str], list[tuple[str, int]]]:
    """Weight labels of a frequency and the (transfer, seed) pairs every one of them finished."""
    subset = [r for r in runs if r["frequency"] == frequency]
    labels = sorted({r["label"] for r in subset})
    pairs = sorted({(r["transfer"], r["seed"]) for r in subset})
    have = {(r["label"], r["transfer"], r["seed"]) for r in subset}
    return labels, [p for p in pairs if all((label, *p) in have for label in labels)]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def label_free_selection(runs: list[dict]) -> tuple[list[dict], dict]:
    """Step 1: no target labels are read here."""
    rows, chosen = [], {}
    for frequency in VARIANTS:
        labels, pairs = complete_pairs(runs, frequency)
        if not pairs:
            continue
        transfers = sorted({t for t, _ in pairs})
        seeds_of = {t: sorted(s for tt, s in pairs if tt == t) for t in transfers}
        index = {(r["label"], r["transfer"], r["seed"]): r for r in runs if r["frequency"] == frequency}
        chosen[frequency] = {}
        for criterion, lower_is_better in SELECTION_CRITERIA.items():
            by_transfer = {
                t: {label: float(np.mean([index[label, t, s]["criteria"].get(criterion, np.nan) for s in seeds_of[t]]))
                    for label in labels}
                for t in transfers
            }
            label, summary = select_most_stable(by_transfer, lower_is_better)
            chosen[frequency][criterion] = label
            for point, values in summary.items():
                rows.append({"frequency": frequency, "criterion": criterion, "label": point, **values,
                             "chosen": point == label, "transfers": len(transfers),
                             "seeds": ";".join(f"{t}:{'/'.join(map(str, seeds_of[t]))}" for t in transfers)})
    return rows, chosen


def summary_rows(scores: dict, rows_by_name: dict[str, callable], pairs: list[tuple[str, int]], frequency: str) -> list[dict]:
    """Seed mean and SD of target-test weighted F1 per row and transfer, reciprocal ranks and MRR over transfers."""
    transfers = sorted({t for t, _ in pairs})
    means = {name: {} for name in rows_by_name}
    out = []
    for t in transfers:
        seeds = sorted(s for tt, s in pairs if tt == t)
        for name, key in rows_by_name.items():
            values = [scores[key(t, s)]["target_test"]["weighted_f1"] for s in seeds if key(t, s) in scores]
            if len(values) != len(seeds):
                continue
            means[name][t] = float(np.mean(values))
            out.append({"frequency": frequency, "row": name, "transfer": t, "seeds": len(seeds),
                        "weighted_f1_mean": means[name][t],
                        "weighted_f1_sd": float(np.std(values, ddof=1)) if len(values) > 1 else ""})
    common = [t for t in transfers if all(t in means[name] for name in rows_by_name)]
    reciprocal = {t: reciprocal_ranks({name: means[name][t] for name in rows_by_name}, lower_is_better=False)
                  for t in common}
    for row in out:
        row["reciprocal_rank"] = reciprocal[row["transfer"]][row["row"]] if row["transfer"] in reciprocal else ""
    for name in rows_by_name:
        values = [means[name][t] for t in common]
        out.append({"frequency": frequency, "row": name, "transfer": "MRR / mean over transfers", "seeds": "",
                    "weighted_f1_mean": float(np.mean(values)) if values else "",
                    "weighted_f1_sd": float(np.std(values, ddof=1)) if len(values) > 1 else "",
                    "reciprocal_rank": float(np.mean([reciprocal[t][name] for t in common])) if common else ""})
    return out


def compile_tables(experiment_root: Path, results_root: Path, hp_criterion: str = "dev_risk") -> None:
    experiment_root = Path(experiment_root)
    tables = check_output_dir(experiment_root / "tables")
    tables.mkdir(parents=True, exist_ok=True)
    runs = find_runs(experiment_root)
    if not runs:
        raise SystemExit(f"No finished soup runs with criteria.json below {experiment_root}")

    # Step 1: label-free.
    write_csv(tables / "criteria_runs.csv", [
        {"label": r["label"], "frequency": r["frequency"], "transfer": r["transfer"], "seed": r["seed"],
         "weights": ";".join(f"{w:.6f}" for w in r["criteria"]["ingredient_weights"]),
         **{c: r["criteria"].get(c, "") for c in ("dev_risk", "src_ce", "im_score", "mean_entropy",
                                                    "entropy_of_mean", "nonfinite_outputs")}}
        for r in runs])
    selection_rows, chosen = label_free_selection(runs)
    write_csv(tables / "selection.csv", selection_rows)
    (tables / "selection.json").write_text(json.dumps({
        "chosen": chosen, "main_criterion": MAIN_SELECTION,
        "rule": "per transfer the seed mean of the criterion ranks the weight points; highest mean reciprocal "
                "rank over transfers wins (ties: higher worst reciprocal rank, then uniform)",
        "target_labels_used": False}, indent=2), encoding="utf-8")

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

    pair_set = sorted({(r["transfer"], r["seed"]) for r in runs})
    for transfer_name, seed in pair_set:
        transfer = get_transfer(transfer_name)
        labels = labels_cache[transfer_name]
        scores["baseline", transfer_name, seed] = (score_baseline(transfer, labels) if seed == SEED else
                                                   score_run(source_only_dir(transfer, seed), transfer, labels))
        for method in SINGLE_METHODS:
            folder = tuned / method / f"seed_{seed}" / transfer_name
            if (folder / "config.json").is_file():
                scores[method, transfer_name, seed] = score_run(folder, transfer, labels)

    points_rows, mrr_rows = [], []
    for frequency in VARIANTS:
        labels, pairs = complete_pairs(runs, frequency)
        if not pairs:
            continue
        for label in labels:
            for t in sorted({t for t, _ in pairs}):
                values = [scores[frequency, label, t, s]["target_test"]["weighted_f1"] for tt, s in pairs if tt == t]
                points_rows.append({"frequency": frequency, "label": label, "transfer": t, "seeds": len(values),
                                    "weighted_f1_mean": float(np.mean(values)),
                                    "weighted_f1_sd": float(np.std(values, ddof=1)) if len(values) > 1 else "",
                                    f"chosen_by_{MAIN_SELECTION}": label == chosen[frequency][MAIN_SELECTION]})
        rows_by_name = {"Source Only": lambda t, s: ("baseline", t, s)}
        rows_by_name.update({name: (lambda m: lambda t, s: (m, t, s))(m) for m, name in SINGLE_METHODS.items()})
        rows_by_name["Uniform soup"] = lambda t, s, f=frequency: (f, UNIFORM_LABEL, t, s)
        c2 = [label for label in labels if label.startswith("w_c2_")]
        if c2:
            rows_by_name[f"C2 soup ({c2[0]})"] = lambda t, s, f=frequency, l=c2[0]: (f, l, t, s)
        pick = chosen[frequency][MAIN_SELECTION]
        rows_by_name[f"C3 soup ({pick}, by {MAIN_SELECTION})"] = lambda t, s, f=frequency, l=pick: (f, l, t, s)
        if UNIFORM_LABEL not in labels:
            del rows_by_name["Uniform soup"]
        mrr_rows.extend(summary_rows(scores, rows_by_name, pairs, frequency))
    write_csv(tables / "report_points_target_test.csv", points_rows)
    write_csv(tables / "report_mrr_target_test.csv", mrr_rows)
    print(f"tables written to {tables}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT / "results" / "weighted_soup_dev_risk",
                        help="folder written by run_weighted_soup.py")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results",
                        help="where results/hp_tuned_<criterion> (single models) and the source-only runs are")
    parser.add_argument("--hp-criterion", default="dev_risk", help="selection of the single-model rows")
    args = parser.parse_args()
    compile_tables(args.root, args.results_dir, args.hp_criterion)


if __name__ == "__main__":
    main()
