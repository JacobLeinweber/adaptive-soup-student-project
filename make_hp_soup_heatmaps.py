"""Heatmaps of the hyperparameter-tuned methods and soups, cross-dataset, five seeds (N5b).

Reads only the T9 run tables written by make_hp_soup_tables.py (one row per transfer x seed x variant x split):

    dev  results/hp_tuned_dev_risk/tables/T9_runs_all_splits.csv  hyperparameters chosen by DEV (AdaTime dev_risk)
    src  results/hp_tuned/tables/T9_runs_all_splits.csv           hyperparameters chosen by SRC (source-validation CE)

(The SRC tables are kept outside results/tables/: make_figures.py merges every T*_runs_all_splits.csv there.)

No raw data and no checkpoints. Target labels enter only through these finished scores; nothing here trains or
chooses a model. Per run (dev, src) and split (target_test is the main figure, target_val the second one):

    project_docs/figures/fig20_hp_soup_heatmap_dev_target_test.png   (fig21 dev target_val, fig22/23 the same for src)
        two panels, weighted F1 (left) and macro F1 (right); rows = models sorted by MRR in each panel;
        columns = the six cross-dataset transfers, then MRR; cell = mean over the seeds, scale 0 to 1, viridis
    results/tables/N5b_<run>_cells.csv     mean, seed SD, min, max, number of seeds, rank and reciprocal rank
                                           per split x metric x model x transfer
    results/tables/N5b_<run>_mrr.csv       MRR and number of common complete-seed transfers per split x metric x model
    results/tables/N5b_<run>_collapse.csv  seeds with source-test weighted F1 below 0.20 per model x transfer
    results/tables/N5b_dev_vs_src.csv      overall weighted and macro F1 and MRR per model, DEV against SRC

MRR: in each transfer every ranked model (Source Only included) is ranked by its mean over the seeds, best = 1, ties
share the best rank; the reciprocal ranks are averaged over the transfers in which every model has every seed.
make_figures.py calls hp_soup_section() when both run tables exist, so project_docs/results.md keeps one generator.

    python make_hp_soup_heatmaps.py      # tables and figures only
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from make_figures import INK, INK_SOFT, ROOT, SURFACE, TABLES, markdown_table, new_figure, save
from src.training.experiments import TRANSFERS
from uda.runs import SEEDS

# Variant name in the T9 tables (after the folder prefix) -> row label. Source Only is ranked like every other model.
MODELS = {
    "baseline": "Source Only (baseline; ranked reference)",
    "deep_coral": "Deep CORAL",
    "dann": "DANN",
    "dsan": "DSAN",
    "soup_final": "Final-checkpoint soup",
    "iterative_soup": "Iterative soup (epoch)",
    "iterative_soup_minibatch": "Iterative soup (mini-batch)",
}
METHODS = ("deep_coral", "dann", "dsan")
METRICS = {"weighted_f1": "Weighted F1", "macro_f1": "Macro F1"}
SPLITS = {"target_test": "target test", "target_val": "target val"}
CROSS_DATASET = tuple(transfer.name for transfer in TRANSFERS if transfer.family == "cross_dataset")
GROUPS = (("Cross Dataset", CROSS_DATASET),)
SHORT = {"PAMAP2": "P2", "RealWorld": "RW", "MHEALTH": "MH"}
COLLAPSE_THRESHOLD = 0.20  # source-test weighted F1 below this counts as a collapsed run
MISSING = "#e1e0d9"


@dataclass(frozen=True)
class Run:
    key: str
    criterion: str
    runs_csv: Path
    combinations: tuple[int, int, int]  # Deep CORAL, DANN, DSAN
    selection_json: Path | None = None


RUNS = (
    Run("dev", "DEV (AdaTime dev_risk)", ROOT / "results" / "hp_tuned_dev_risk" / "tables" / "T9_runs_all_splits.csv",
        (73, 33, 13), ROOT / "results" / "hp_tuned_dev_risk" / "selection.json"),
    # The SRC run left no selection.json in the repository; 48 / 28 / 83 is what select_hyperparameters() of
    # run_hp_soup_experiment.py returns on results/hp_search/cross_dataset_seed52/criteria.csv.
    Run("src", "SRC (source-validation CE)", ROOT / "results" / "hp_tuned" / "tables" / "T9_runs_all_splits.csv",
        (48, 28, 83)),
)


@dataclass
class Panel:
    split: str
    metric: str
    means: pd.DataFrame  # models x transfers, mean over the seeds
    sds: pd.DataFrame  # models x transfers, sample SD over the seeds
    counts: pd.DataFrame  # models x transfers, number of seeds with a finite score
    reciprocal: pd.DataFrame  # models x common transfers
    mrr: pd.Series
    common: list[str]
    order: list[str]  # models, best MRR first


# ---------------------------------------------------------------- computation (no plotting, tested)

def load_runs(path: Path) -> pd.DataFrame:
    runs = pd.read_csv(path)
    runs["model"] = runs["variant"].str.split("/").str[-1]
    unknown = sorted(set(runs["model"]) - set(MODELS))
    if unknown:
        raise ValueError(f"Unknown variants in {path}: {unknown}")
    duplicated = runs.duplicated(["transfer", "seed", "model", "split"])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} duplicated rows in {path}")
    return runs


def finite_scores(runs: pd.DataFrame, split: str, metric: str) -> pd.DataFrame:
    rows = runs[runs["split"] == split]
    return rows[np.isfinite(rows[metric].astype(float))]


def complete_transfers(runs: pd.DataFrame, split: str, metric: str, models, transfers, seeds) -> list[str]:
    """Transfers in which every model has a finite score for every seed."""
    rows = finite_scores(runs, split, metric)
    have = set(zip(rows["model"], rows["transfer"], rows["seed"]))
    return [t for t in transfers if all((m, t, s) in have for m in models for s in seeds)]


def reciprocal_ranks(means: pd.DataFrame) -> pd.DataFrame:
    """1 / rank per column (transfer); rank 1 = highest mean, ties share the best rank."""
    return 1.0 / means.rank(axis=0, ascending=False, method="min")


def panel(runs: pd.DataFrame, split: str, metric: str, models, transfers, seeds) -> Panel:
    rows = finite_scores(runs, split, metric)
    grouped = rows.groupby(["model", "transfer"])[metric]

    def table(values: pd.Series) -> pd.DataFrame:
        return values.unstack("transfer").reindex(index=list(models), columns=list(transfers))

    means, sds, counts = table(grouped.mean()), table(grouped.std(ddof=1)), table(grouped.count()).fillna(0).astype(int)
    common = complete_transfers(runs, split, metric, models, transfers, seeds)
    reciprocal = reciprocal_ranks(means[common])
    mrr = reciprocal.mean(axis=1) if common else pd.Series(np.nan, index=list(models))
    overall = means.mean(axis=1)
    order = sorted(models, key=lambda m: (-mrr[m] if np.isfinite(mrr[m]) else np.inf,
                                          -overall[m] if np.isfinite(overall[m]) else np.inf, list(models).index(m)))
    return Panel(split, metric, means, sds, counts, reciprocal, mrr, common, order)


def collapse_counts(runs: pd.DataFrame, models, transfers, seeds, threshold: float = COLLAPSE_THRESHOLD) -> pd.DataFrame:
    """Per model x transfer: seeds whose source-test weighted F1 is below the threshold."""
    source = runs[runs["split"] == "source_test"]
    rows = []
    for model in models:
        for transfer in transfers:
            scores = source[(source["model"] == model) & (source["transfer"] == transfer)]
            collapsed = sorted(int(seed) for seed in scores.loc[scores["weighted_f1"] < threshold, "seed"])
            rows.append({"model": model, "transfer": transfer, "n_seeds": int(scores["seed"].isin(seeds).sum()),
                         "n_collapsed": len(collapsed), "collapsed_seeds": " ".join(map(str, collapsed)),
                         "min_source_test_weighted_f1": scores["weighted_f1"].min()})
    return pd.DataFrame(rows)


def overall_scores(runs: pd.DataFrame, split: str, metric: str, models, transfers, seeds) -> pd.DataFrame:
    """Mean over transfers per seed, then mean and SD over the seeds (the convention of the T9 summary)."""
    rows = finite_scores(runs, split, metric)
    rows = rows[rows["transfer"].isin(transfers) & rows["seed"].isin(seeds)]
    per_seed = rows.groupby(["model", "seed"])[metric].mean().unstack("seed").reindex(list(models))
    return pd.DataFrame({"mean": per_seed.mean(axis=1), "sd": per_seed.std(axis=1, ddof=1)})


# ---------------------------------------------------------------- figure

def short_label(transfer: str) -> str:
    source, target = transfer.split("_to_")
    return f"{SHORT.get(source, source)} → {SHORT.get(target, target)}"


def text_color(rgba) -> str:
    luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
    return INK if luminance > 0.45 else "white"


def figure_heatmaps(run: Run, panels: list[Panel], name: str) -> str:
    cmap, norm = colormaps["viridis"], Normalize(0.0, 1.0)
    transfers = [t for _, members in GROUPS for t in members]
    n_rows, gap = len(MODELS), 0.35
    figure, axes = new_figure(1, len(panels), (17.5, 0.5 * n_rows + 3.0))
    for axis, data in zip(axes, panels):
        columns = list(range(len(transfers))) + [len(transfers) + gap]
        for i, model in enumerate(data.order):
            values = [*data.means.loc[model, transfers], data.mrr[model]]
            for x, value in zip(columns, values):
                color = cmap(norm(value)) if np.isfinite(value) else MISSING
                axis.add_patch(Rectangle((x - 0.5, i - 0.5), 1, 1, facecolor=color, edgecolor=SURFACE, linewidth=1.2))
                axis.text(x, i, f"{value:.2f}" if np.isfinite(value) else "–", ha="center", va="center", fontsize=8.5,
                          color=text_color(color) if np.isfinite(value) else INK_SOFT)
        start = 0
        for group, members in GROUPS:
            axis.plot([start - 0.45, start + len(members) - 0.55], [-0.62, -0.62], color=INK_SOFT, linewidth=0.8,
                      clip_on=False)
            axis.text(start + (len(members) - 1) / 2, -0.72, group, ha="center", va="bottom", fontsize=9,
                      fontweight="bold", color=INK)
            start += len(members)
        axis.set_xlim(-0.5, columns[-1] + 0.5)
        axis.set_ylim(n_rows - 0.5, -0.5)
        axis.set_xticks(columns, [short_label(t) for t in transfers] + ["MRR"], rotation=45, ha="right",
                        rotation_mode="anchor", fontsize=9, color=INK)
        axis.set_yticks(range(n_rows), [MODELS[m] for m in data.order], fontsize=9, color=INK)
        for side in ("left", "bottom"):
            axis.spines[side].set_visible(False)
        axis.set_title(f"{METRICS[data.metric]}\nMRR {len(data.common)}/{len(transfers)} common complete-seed transfers",
                       fontsize=10.5, color=INK, pad=26)
    figure.subplots_adjust(left=0.1, right=0.93, wspace=0.55, top=0.78, bottom=0.19)
    bar = figure.colorbar(ScalarMappable(norm, cmap), cax=figure.add_axes([0.945, 0.19, 0.007, 0.59]))
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors=INK_SOFT, length=0)
    bar.set_label("Score (0 to 1); MRR on the same scale", fontsize=8.5, color=INK_SOFT)
    figure.suptitle(f"Hyperparameter-tuned methods and soups, cross-dataset, {SPLITS[panels[0].split]}: "
                    f"mean over {len(SEEDS)} seeds per cell", fontsize=12, color=INK, y=0.99)
    figure.text(0.5, 0.93, f"Hyperparameters selected label-free by {run.criterion}: "
                + " / ".join(str(c) for c in run.combinations), ha="center", fontsize=9.5, color=INK_SOFT)
    return save(figure, name)


# ---------------------------------------------------------------- tables

def check_selection(run: Run) -> None:
    if run.selection_json is None:
        return
    selection = json.loads(run.selection_json.read_text(encoding="utf-8"))
    chosen = tuple(int(selection["hyperparameters"][method]["combination"]) for method in METHODS)
    criterion = selection.get("selection_criterion")
    if chosen != run.combinations or criterion != run.key.replace("dev", "dev_risk").replace("src", "src_ce"):
        raise ValueError(f"{run.selection_json} names {criterion} {chosen}, expected {run.combinations}")


def check_complete(run: Run, runs: pd.DataFrame) -> None:
    expected = {(t, s, m, split) for t in CROSS_DATASET for s in SEEDS for m in MODELS
                for split in ("source_test", "target_train", "target_val", "target_test")}
    missing = expected - set(zip(runs["transfer"], runs["seed"], runs["model"], runs["split"]))
    if missing:
        raise SystemExit(f"{run.runs_csv}: {len(missing)} of {len(expected)} rows missing, e.g. {sorted(missing)[:3]}")


def write_tables(run: Run, panels: list[Panel], collapse: pd.DataFrame) -> None:
    cells, mrr = [], []
    for data in panels:
        for model in MODELS:
            for transfer in data.means.columns:
                in_mrr = transfer in data.common
                cells.append({"split": data.split, "metric": data.metric, "model": model, "transfer": transfer,
                              "n_seeds": int(data.counts.loc[model, transfer]), "mean": data.means.loc[model, transfer],
                              "sd": data.sds.loc[model, transfer], "in_mrr": in_mrr,
                              "rank": 1 / data.reciprocal.loc[model, transfer] if in_mrr else np.nan,
                              "reciprocal_rank": data.reciprocal.loc[model, transfer] if in_mrr else np.nan})
            mrr.append({"split": data.split, "metric": data.metric, "model": model, "mrr": data.mrr[model],
                        "n_common_transfers": len(data.common), "n_transfers": len(data.means.columns),
                        "row_position": data.order.index(model) + 1})
    pd.DataFrame(cells).to_csv(TABLES / f"N5b_{run.key}_cells.csv", index=False, float_format="%.6f")
    pd.DataFrame(mrr).to_csv(TABLES / f"N5b_{run.key}_mrr.csv", index=False, float_format="%.6f")
    collapse.to_csv(TABLES / f"N5b_{run.key}_collapse.csv", index=False, float_format="%.6f")
    for name in ("cells", "mrr", "collapse"):
        print(f"Saved: results/tables/N5b_{run.key}_{name}.csv")


def evaluate(run: Run, first_figure: int) -> dict:
    """Tables and the two figures of one run; returns what the results-page section needs."""
    check_selection(run)
    runs = load_runs(run.runs_csv)
    check_complete(run, runs)
    panels = {(split, metric): panel(runs, split, metric, MODELS, CROSS_DATASET, SEEDS)
              for split in SPLITS for metric in METRICS}
    collapse = collapse_counts(runs, MODELS, CROSS_DATASET, SEEDS)
    write_tables(run, list(panels.values()), collapse)
    figures = {split: figure_heatmaps(run, [panels[split, metric] for metric in METRICS],
                                      f"fig{first_figure + index}_hp_soup_heatmap_{run.key}_{split}.png")
               for index, split in enumerate(SPLITS)}
    overall = {(split, metric): overall_scores(runs, split, metric, MODELS, CROSS_DATASET, SEEDS)
               for split in SPLITS for metric in METRICS}
    return {"run": run, "runs": runs, "panels": panels, "collapse": collapse, "figures": figures, "overall": overall}


def comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for key, result in results.items():
        for split in SPLITS:
            for model in MODELS:
                row = {"criterion": key, "split": split, "model": model}
                for metric in METRICS:
                    row[f"{metric}_mean"] = result["overall"][split, metric].loc[model, "mean"]
                    row[f"{metric}_sd"] = result["overall"][split, metric].loc[model, "sd"]
                    row[f"mrr_{metric}"] = result["panels"][split, metric].mrr[model]
                collapse = result["collapse"][result["collapse"]["model"] == model]
                row["collapsed_runs"] = int(collapse["n_collapsed"].sum())
                row["runs"] = int(collapse["n_seeds"].sum())
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "N5b_dev_vs_src.csv", index=False, float_format="%.6f")
    print("Saved: results/tables/N5b_dev_vs_src.csv")
    return table


def build(first_figure: int = 20) -> dict[str, dict]:
    results = {run.key: evaluate(run, first_figure + 2 * index) for index, run in enumerate(RUNS)}
    results["comparison"] = comparison_table(results)
    return results


# ---------------------------------------------------------------- results page

def pct(value: float) -> str:
    return f"{100 * value:.1f}" if np.isfinite(value) else "–"


def method_findings(result: dict) -> list[list[str]]:
    """Per model: transfers below Source Only, largest seed SD, collapsed runs (target test, weighted F1)."""
    data = result["panels"]["target_test", "weighted_f1"]
    rows = []
    for model in MODELS:
        if model == "baseline":
            continue
        below = int((data.means.loc[model] < data.means.loc["baseline"]).sum())
        worst = data.sds.loc[model].idxmax()
        collapse = result["collapse"][result["collapse"]["model"] == model]
        rows.append([MODELS[model], f"{below}/{len(CROSS_DATASET)}", pct(data.sds.loc[model].median()),
                     f"{pct(data.sds.loc[model, worst])} ({short_label(worst)})",
                     f"{int(collapse['n_collapsed'].sum())}/{int(collapse['n_seeds'].sum())}"])
    return rows


def hp_soup_section(first_figure: int = 20) -> list[str]:
    results = build(first_figure)
    dev, src, table = results["dev"], results["src"], results["comparison"]
    test = table[table["split"] == "target_test"].set_index(["model", "criterion"])
    rows = [[MODELS[m], *(f"{pct(test.loc[(m, k), f'{metric}_mean'])} ± {pct(test.loc[(m, k), f'{metric}_sd'])}"
                          for metric in METRICS for k in ("dev", "src")),
             *(f"{test.loc[(m, k), f'mrr_{metric}']:.2f}" for metric in METRICS for k in ("dev", "src"))]
            for m in MODELS]
    page = ["## Hyperparameter-tuned methods and soups: DEV against SRC (cross-dataset, five seeds)", "",
            "**Setup.** Deep CORAL, DANN and DSAN each use one group-level setting from the hyperparameter search "
            "(section above), chosen without target labels: by SRC, the smallest mean source-validation cross-entropy over "
            "the six transfers (combinations 48 / 28 / 83 for Deep CORAL / DANN / DSAN), or by DEV, the smallest mean of "
            "AdaTime's original deep embedded validation risk, column `dev_risk` of the search (domain classifier seed 52; "
            "not the corrected DEV of the section above; a combination whose DEV is not finite on every transfer is "
            "skipped): 73 / 33 / 13. With "
            "these settings the final-checkpoint soup averages the three final models uniformly, and the two iterative "
            "soups merge the three after every epoch or every mini-batch. Every run continues the source-only model of its "
            "own seed for 30 epochs (CUDA GPU of the project partner); Source Only is that source-only model and is ranked "
            "like the other rows. Target labels are used only for scoring.", "",
            "**Reading the heatmaps.** A cell is the mean over the five seeds. MRR: in each transfer the seven rows are "
            "ranked by that mean (best = 1, ties share the best rank), the reciprocal ranks are averaged over the transfers "
            "in which every row has all five seeds (here 6 of 6). Rows are sorted by MRR, separately in each panel. MRR only "
            "compares the seven rows of one figure; DEV and SRC share only the Source Only row. Seed SD per cell: "
            "`results/tables/N5b_<dev|src>_cells.csv`; collapses (source-test weighted F1 below 0.20): "
            "`N5b_<dev|src>_collapse.csv`.", ""]
    captions = [(dev, "target_test", "DEV selection, target test (main figure)."),
                (dev, "target_val", "DEV selection, target val."),
                (src, "target_test", "SRC selection, target test."),
                (src, "target_val", "SRC selection, target val.")]
    for number, (result, split, caption) in enumerate(captions, start=first_figure):
        page += [f"**Figure {number}.** {caption}", "", f"![Figure {number}]({result['figures'][split]})", ""]
    page += ["**DEV against SRC** (target test; mean over the six transfers per seed, then mean ± SD over the five seeds, "
             "in %; MRR as in the figures; `results/tables/N5b_dev_vs_src.csv`):", "",
             markdown_table(["Model", "Weighted F1 DEV", "Weighted F1 SRC", "Macro F1 DEV", "Macro F1 SRC",
                             "MRR wF1 DEV", "MRR wF1 SRC", "MRR mF1 DEV", "MRR mF1 SRC"], rows)]
    header = ["Model", "Transfers below Source Only", "Median seed SD", "Largest seed SD", "Collapsed runs"]
    for key, result in (("DEV", dev), ("SRC", src)):
        page += [f"**{key}: weakness and seed spread** (target test, weighted F1, points; collapsed = source-test "
                 f"weighted F1 below 0.20, of 30 runs):", "", markdown_table(header, method_findings(result))]
    return page


def main() -> None:
    build()


if __name__ == "__main__":
    main()
