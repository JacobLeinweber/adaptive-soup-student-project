"""Figures and the results-page section for the hyperparameter search (T10, cross-dataset, seed 52).

Built only from the T10 tables in results/tables/ (written by make_hp_search_tables.py and make_hp_search_check.py)
and from the T12 usability table of DEV; reads no raw data, no labels and no checkpoints. make_figures.py calls
hp_search_section() when these tables exist. Figures:

    project_docs/figures/fig16_hp_search_selection.png      target-test weighted F1 of the chosen combinations
    project_docs/figures/fig17_hp_search_rank_correlation.png   Spearman of every criterion with the oracle
    project_docs/figures/fig18_hp_search_parameters.png     target-val weighted F1 against the three parameters
    project_docs/figures/fig19_dsan_stability.png           collapsed transfers per DSAN combination

Target test appears only for combinations that were already chosen, and for the two fixed reference combinations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, to_rgb

from make_figures import (AXIS, GREY, GRID, INK, INK_SOFT, METHOD_COLORS, METHOD_NAMES, SURFACE, TABLES, markdown_table,
                          new_figure, save, signed, tint)

METHODS = ("deep_coral", "dann", "dsan")
RULES = {"combination_0": "Comb. 0", "combination_1": "Comb. 1", "src_ce": "SRC CE", "src_macro_f1": "SRC macro-F1",
         "dev_ce": "DEV", "fst_ce": "FST CE", "fst_macro_f1": "FST macro-F1", "oracle": "Oracle"}
RULE_KIND = {"combination_0": "reference", "combination_1": "reference", "src_ce": "label-free", "src_macro_f1": "label-free",
             "dev_ce": "label-free", "fst_ce": "few-shot", "fst_macro_f1": "few-shot", "oracle": "oracle"}
CORRELATION_RULES = {"src_ce": "SRC CE", "src_macro_f1": "SRC macro-F1", "dev_ce": "DEV", "dev_ce_adatime": "DEV (old)",
                     "fst_ce": "FST CE", "fst_macro_f1": "FST macro-F1"}
DSAN_T7_RATIO = 0.8482302689625306


class Search:
    def __init__(self) -> None:
        self.criteria = pd.read_csv(TABLES / "T10_criteria.csv")
        self.selection = pd.read_csv(TABLES / "T10_selection.csv")
        self.scores = pd.read_csv(TABLES / "T10_selection_scores.csv")
        self.summary = pd.read_csv(TABLES / "T10_selection_summary.csv")
        self.correlation = pd.read_csv(TABLES / "T10_rank_correlation.csv")
        self.parameters = pd.read_csv(TABLES / "T10_parameter_effects.csv")
        self.dsan = pd.read_csv(TABLES / "T10_dsan_stability.csv")
        self.comb = pd.read_csv(TABLES / "T10_comb1_vs_comb0.csv")
        self.flags = pd.read_csv(TABLES / "T10_import_flags.csv")
        self.checks = pd.read_csv(TABLES / "T10_import_checks.csv")
        self.device = pd.read_csv(TABLES / "T10_device_check_summary.csv")
        usability = TABLES / "T12_dev_usability.csv"
        self.usability = pd.read_csv(usability) if usability.is_file() else None
        self.transfers = sorted(self.criteria["transfer"].unique())
        self.k = int(self.criteria["combination"].nunique())

    def summary_row(self, method: str, selection: str, rule: str) -> pd.Series:
        rows = self.summary[(self.summary["method"] == method) & (self.summary["selection"] == selection)
                            & (self.summary["criterion"] == rule)]
        return rows.iloc[0]

    def chosen(self, method: str, rule: str) -> pd.Series:
        rows = self.selection[(self.selection["method"] == method) & (self.selection["selection"].isin(["group", "fixed"]))
                              & (self.selection["criterion"] == rule)]
        return rows.iloc[0]

    def check(self, text: str) -> str:
        rows = self.checks[self.checks["check"].str.startswith(text)]
        return str(rows["value"].iloc[0]) if len(rows) else ""


def rule_color(method: str, rule: str):
    kind = RULE_KIND[rule]
    if kind == "reference":
        return tint(GREY, 0.45)
    if kind == "few-shot":
        return tint(METHOD_COLORS[method], 0.45)
    if kind == "oracle":
        return SURFACE
    return METHOD_COLORS[method]


def figure_selection(data: Search) -> str:
    rules = list(RULES)
    figure, axes = new_figure(2, len(METHODS), (4.6 * len(METHODS) + 0.6, 7.6), sharey=True)
    for row, selection in enumerate(("group", "per_transfer")):
        for col, method in enumerate(METHODS):
            axis = axes[row, col]
            for x, rule in enumerate(rules):
                values = data.scores[(data.scores["method"] == method) & (data.scores["criterion"] == rule)
                                     & (data.scores["selection"].isin([selection, "fixed"]))]["target_test_weighted_f1"] * 100
                mean = values.mean()
                color = rule_color(method, rule)
                axis.bar(x, mean, width=0.68, color=color, edgecolor=METHOD_COLORS[method] if rule == "oracle" else color,
                         linewidth=1.4, zorder=2)
                axis.scatter(x + np.linspace(-0.18, 0.18, len(values)), values, s=10, color=INK_SOFT, zorder=3, linewidths=0)
                axis.text(x, mean + 1.5, f"{mean:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK, zorder=5,
                          bbox={"boxstyle": "round,pad=0.15", "facecolor": SURFACE, "edgecolor": "none", "alpha": 0.9})
            axis.set_xticks(range(len(rules)), [RULES[r] for r in rules], rotation=40, ha="right", fontsize=8, color=INK)
            axis.yaxis.grid(True, color=GRID, linewidth=0.8)
            axis.set_axisbelow(True)
            axis.set_ylim(0, 100)
            title = "one combination for the group" if selection == "group" else "one combination per transfer"
            axis.set_title(f"{METHOD_NAMES[method]}: {title}", fontsize=9.5, color=INK, loc="left")
            if col == 0:
                axis.set_ylabel("Weighted F1, target test (%)", fontsize=9, color=INK)
    figure.tight_layout()
    return save(figure, "fig16_hp_search_selection.png")


def figure_correlation(data: Search) -> str:
    rules = list(CORRELATION_RULES)
    figure, axes = new_figure(1, len(METHODS), (4.4 * len(METHODS) + 0.6, 3.9), sharey=True)
    for col, method in enumerate(METHODS):
        axis = axes[col]
        pairs = data.correlation[(data.correlation["method"] == method)
                                 & ~data.correlation["transfer"].isin(["group mean", "mean over transfers"])]
        for x, rule in enumerate(rules):
            values = pairs[pairs["criterion"] == rule]["spearman"]
            axis.scatter(x + np.linspace(-0.16, 0.16, len(values)), values, s=16, color=tint(METHOD_COLORS[method], 0.5),
                         zorder=3, linewidths=0)
            axis.scatter(x, values.mean(), s=70, marker="_", color=INK, linewidths=2.2, zorder=4)
            axis.text(x + 0.3, values.mean(), f"{values.mean():.2f}", fontsize=7.5, color=INK, va="center")
        axis.axhline(0, color=AXIS, linewidth=1.0, zorder=1)
        axis.set_xticks(range(len(rules)), [CORRELATION_RULES[r] for r in rules], rotation=35, ha="right", fontsize=8, color=INK)
        axis.yaxis.grid(True, color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.set_ylim(-1, 1)
        axis.set_title(METHOD_NAMES[method], fontsize=9.5, color=INK, loc="left")
        if col == 0:
            axis.set_ylabel("Spearman with target-val weighted F1", fontsize=9, color=INK)
    figure.tight_layout()
    return save(figure, "fig17_hp_search_rank_correlation.png")


def combination_means(data: Search) -> pd.DataFrame:
    frame = data.criteria.groupby(["method", "combination"]).agg(
        oracle=("oracle", "mean"), learning_rate=("learning_rate", "first"), source_ce_weight=("source_ce_weight", "first"),
        alignment_weight=("alignment_weight", "first"), collapsed=("collapsed", "sum")).reset_index()
    return frame


def figure_parameters(data: Search) -> str:
    means = combination_means(data)
    rates = sorted(means["learning_rate"].unique())
    figure, axes = new_figure(len(METHODS), 3, (12.6, 3.0 * len(METHODS) + 0.6), sharey=True)
    for row, method in enumerate(METHODS):
        pool = means[means["method"] == method]
        color = METHOD_COLORS[method]
        for col, (column, label) in enumerate((("learning_rate", "learning rate"), ("source_ce_weight", "source weight"),
                                               ("alignment_weight", "alignment weight"))):
            axis = axes[row, col]
            if column == "learning_rate":
                x = pool["learning_rate"].map({r: k for k, r in enumerate(rates)}) + \
                    np.random.default_rng(52).uniform(-0.18, 0.18, len(pool))
                axis.set_xticks(range(len(rates)), [f"{r:g}" for r in rates], fontsize=8, color=INK)
            else:
                x = pool[column]
            stable = pool["collapsed"] == 0
            axis.scatter(x[stable], pool["oracle"][stable] * 100, s=16, color=color, linewidths=0, zorder=3,
                         label="no collapsed transfer")
            axis.scatter(x[~stable], pool["oracle"][~stable] * 100, s=18, facecolors=SURFACE, edgecolors=color,
                         linewidths=1.0, zorder=3, label="at least one collapsed transfer")
            references = pool[pool["combination"] <= 1]
            rx = references["learning_rate"].map({r: k for k, r in enumerate(rates)}) if column == "learning_rate" else references[column]
            axis.scatter(rx, references["oracle"] * 100, s=46, marker="D", facecolors=SURFACE, edgecolors=INK, linewidths=1.2,
                         zorder=4, label="combinations 0 and 1")
            axis.yaxis.grid(True, color=GRID, linewidth=0.8)
            axis.set_axisbelow(True)
            axis.set_xlabel(label, fontsize=8.5, color=INK)
            if col == 0:
                axis.set_ylabel(f"{METHOD_NAMES[method]}\ntarget-val WF1 (%)", fontsize=9, color=INK)
            if row == 0 and col == 2:
                axis.legend(fontsize=7.5, frameon=False, loc="upper right")
    figure.tight_layout()
    return save(figure, "fig18_hp_search_parameters.png")


def figure_dsan(data: Search) -> str:
    frame = data.dsan
    rates = sorted(frame["learning_rate"].unique())
    green = to_rgb(METHOD_COLORS["dsan"])
    smooth = LinearSegmentedColormap.from_list("dsan", [tint(METHOD_COLORS["dsan"], 0.88), green, tuple(c * 0.4 for c in green)])
    ramp = ListedColormap([smooth(k / 6) for k in range(7)])  # one step per number of collapsed transfers (0 to 6)
    steps = BoundaryNorm(np.arange(-0.5, 7.0, 1.0), ramp.N)
    figure, axes = new_figure(1, len(rates), (3.1 * len(rates) + 1.2, 3.5), sharey=True, sharex=True)
    for k, rate in enumerate(rates):
        axis = axes[k]
        pool = frame[frame["learning_rate"] == rate]
        points = axis.scatter(pool["source_ce_weight"], pool["alignment_weight"], c=pool["collapsed_transfers"], cmap=ramp,
                              norm=steps, s=34, edgecolors=INK_SOFT, linewidths=0.5, zorder=3)
        grid = np.linspace(0, 10.5, 50)
        for factor, style in ((1, "-"), (2, (0, (3, 2)))):
            axis.plot(grid, grid * DSAN_T7_RATIO * factor, color=INK_SOFT, linewidth=1.0, linestyle=style, zorder=2)
        axis.set_xlim(0, 10.5)
        axis.set_ylim(0, 10.5)
        axis.set_title(f"learning rate {rate:g} ({len(pool)} comb.)", fontsize=9, color=INK, loc="left")
        axis.set_xlabel("source weight", fontsize=8.5, color=INK)
        axis.yaxis.grid(True, color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        if k == 0:
            axis.set_ylabel("LMMD weight", fontsize=8.5, color=INK)
    bar = figure.colorbar(points, ax=list(np.atleast_1d(axes)), fraction=0.025, pad=0.02, ticks=range(7))
    bar.set_label("collapsed transfers (of 6)", fontsize=8.5, color=INK)
    bar.ax.tick_params(labelsize=8, colors=INK_SOFT)
    return save(figure, "fig19_dsan_stability.png")


def pct(value: float) -> str:
    return f"{value * 100:.1f}"


def observations(data: Search) -> list[str]:
    lines = []
    for selection, name in (("group", "one combination for the group"), ("per_transfer", "one combination per transfer")):
        row = {rule: data.summary_row("mean of the methods", selection, rule) for rule in RULES}
        best_label_free = max(("src_ce", "src_macro_f1", "dev_ce"), key=lambda r: row[r]["target_test_weighted_f1_mean"])
        lines.append(f"{name.capitalize()}, mean of the three methods: the best label-free criterion ({RULES[best_label_free]}) "
                     f"reaches {pct(row[best_label_free]['target_test_weighted_f1_mean'])} % weighted F1 on target test, "
                     f"combination 0 {pct(row['combination_0']['target_test_weighted_f1_mean'])} %, combination 1 "
                     f"{pct(row['combination_1']['target_test_weighted_f1_mean'])} %, FST macro-F1 "
                     f"{pct(row['fst_macro_f1']['target_test_weighted_f1_mean'])} % and the oracle "
                     f"{pct(row['oracle']['target_test_weighted_f1_mean'])} %.")
    dev = data.summary_row("dsan", "group", "dev_ce")
    lines.append(f"DEV chooses for DSAN a combination whose model collapses in {int(dev['collapsed_transfers'])} of 6 transfers "
                 f"(weighted F1 on target test {pct(dev['target_test_weighted_f1_mean'])} %); the mean DEV over the transfers is "
                 "dominated by single, very negative values.")
    overall = data.correlation[data.correlation["transfer"] == "mean over 18 pairs"].set_index("criterion")["spearman"]
    lines.append("Mean Spearman correlation with the oracle over the 18 transfer-method pairs: "
                 + ", ".join(f"{CORRELATION_RULES[c]} {overall[c]:.2f}" for c in CORRELATION_RULES) + ".")
    stable = data.dsan[data.dsan["origin"] == "random"]
    inside = stable[stable["ratio_to_t7_limit"] <= 1]
    lines.append(f"DSAN: {int(stable['stable'].sum())} of {len(stable)} random combinations have no collapsed transfer; with an "
                 f"LMMD-to-source ratio at most the AdaTime ratio (the largest without collapse in T7) "
                 f"{int(inside['stable'].sum())} of {len(inside)}, above it {int(stable[stable['ratio_to_t7_limit'] > 1]['stable'].sum())} "
                 f"of {int((stable['ratio_to_t7_limit'] > 1).sum())}.")
    flags = data.flags[data.flags["learning_rate"] == "all"].set_index("method")
    lines.append(f"Deep CORAL and DANN never collapse, also not at learning rate 1e-2; DSAN collapses in "
                 f"{int(flags.at['dsan', 'collapsed_source_test_wf1_lt_20'])} of 600 runs.")
    return lines


def hp_search_section(first_figure: int = 16) -> list[str]:
    """Figures 16 to 19 and the markdown lines of the section; every number comes from the T10 (and T12) tables."""
    data = Search()
    figures = [figure_selection(data), figure_correlation(data), figure_parameters(data), figure_dsan(data)]
    device = {(row.column, row.effect): float(row.median_abs_diff) for row in data.device.itertuples()
              if row.quantity.startswith("WF1")}  # median absolute differences (and the seed SD as yardstick)
    page = ["## Hyperparameter search, cross-dataset (seed 52, pre-experiment)", "",
            "**No configuration is fixed here.** This section reports what each selection rule would choose and how good the "
            "choice is; the decision is open. Target labels were used only by the few-shot rule (FST, 25 labelled target-val "
            "windows), by the oracle (all of target val, upper bound) and for scoring. Target test is read only for "
            "combinations that a rule has already chosen and for the two fixed reference combinations.", "",
            f"**Setup.** AdaTime's random search over learning rate, source weight and alignment weight "
            f"([hp_search_protocol.md](hp_search_protocol.md)), {data.k} combinations per method, each run on all six "
            "cross-dataset transfers, every run continuing the supplied seed-52 source-only model for 30 epochs. "
            "Combination 0 is the Stage-2 setting (AdaTime weights, learning rate 3e-4), combination 1 AdaTime's "
            "`hparams.py` (same weights, learning rate 5e-4 for Deep CORAL and 1e-3 for DANN and DSAN). All "
            f"{len(data.criteria)} runs were computed on a CUDA GPU with tag `hp-search-v1`; all combinations are complete "
            "and no run failed (`results/tables/T10_import_checks.csv`).", "",
            "**Device.** The Stage-2 runs are from Apple MPS. Combination 0 on CUDA differs from the same setting on MPS "
            f"about as much as another seed does: weighted F1 on target test by a median of "
            f"{device[('target_test_weighted_f1', 'training_device')] * 100:.1f} points "
            f"(median SD over the five seeds of the shared start: "
            f"{device[('target_test_weighted_f1', 'seed (shared start, MPS)')] * 100:.1f}), on source test by "
            f"{device[('source_test_weighted_f1', 'training_device')] * 100:.1f} (seed SD "
            f"{device[('source_test_weighted_f1', 'seed (shared start, MPS)')] * 100:.1f}). The numbers of this section "
            "are therefore compared only among themselves, not with the Stage-2 tables.", "",
            "**Selection rules.** Label-free: SRC = cross-entropy or macro-F1 on source validation; DEV = deep embedded "
            "validation in the version after the DEV audit (T12): cross-entropy per window, control-variate coefficient set "
            "to 0 when all importance weights are equal, domain classifier seed 52. Few-shot: FST = cross-entropy or "
            "macro-F1 on 5 fixed labelled target-val windows per class. Upper bound: oracle = weighted F1 on all of target "
            "val. *One combination for the group* (main variant): the criterion averaged over the six transfers decides; "
            "*one per transfer* (additional): every transfer takes its own best combination. Ties go to the smaller "
            "combination id.", ""]
    if data.usability is not None:
        usable = data.usability[(data.usability["variant"] == "dev_ce_guarded") & (data.usability["criterion"].str.startswith("usable"))]
        verdicts = ", ".join(f"{row.study}: {'usable' if row.met == 'yes' else 'not usable'}" for row in usable.itertuples())
        page += [f"The DEV audit (T12) found DEV not usable by its pre-registered criteria on our splits ({verdicts}; "
                 "`results/tables/T12_dev_usability.csv`, decision in [decisions.md](decisions.md)); it is listed for "
                 "completeness.", ""]

    for selection, title in (("group", "one combination for the cross-dataset group (main variant)"),
                             ("per_transfer", "one combination per transfer (additional variant)")):
        page += [f"**Weighted F1 on target test (%), {title}**: mean ± SD over the six transfers; in brackets the "
                 "difference to the oracle in points.", ""]
        rows = []
        for method in METHODS:
            cells = []
            for rule in RULES:
                row = data.summary_row(method, selection, rule)
                gap = "" if rule == "oracle" else f" ({signed(row['target_test_weighted_f1_mean_minus_oracle'] * 100)})"
                cells.append(f"{pct(row['target_test_weighted_f1_mean'])} ± {row['target_test_weighted_f1_sd'] * 100:.1f}{gap}")
            rows.append([METHOD_NAMES[method], *cells])
        mean_cells = []
        for rule in RULES:
            row = data.summary_row("mean of the methods", selection, rule)
            gap = "" if rule == "oracle" else f" ({signed(row['target_test_weighted_f1_mean_minus_oracle'] * 100)})"
            mean_cells.append(f"{pct(row['target_test_weighted_f1_mean'])}{gap}")
        rows.append(["Mean of the methods", *mean_cells])
        page += [markdown_table(["Method", *RULES.values()], rows)]

    page += ["**Macro-F1 on target test (%)**, one combination for the group, mean over the six transfers.", ""]
    rows = [[METHOD_NAMES[m], *(pct(data.summary_row(m, "group", r)["target_test_macro_f1_mean"]) for r in RULES)] for m in METHODS]
    rows.append(["Mean of the methods", *(pct(data.summary_row("mean of the methods", "group", r)["target_test_macro_f1_mean"]) for r in RULES)])
    page += [markdown_table(["Method", *RULES.values()], rows)]

    page += ["**Chosen combinations** (one for the group): id, learning rate, source weight, alignment weight; in brackets "
             "the number of transfers in which the chosen model collapses (weighted F1 on source test below 20 %).", ""]
    rows = []
    for method in METHODS:
        cells = []
        for rule in RULES:
            chosen = data.chosen(method, rule)
            collapsed = int(data.summary_row(method, "group", rule)["collapsed_transfers"])
            cells.append(f"{int(chosen['combination'])}: {chosen['learning_rate']:g} / {chosen['source_ce_weight']:.2f} / "
                         f"{chosen['alignment_weight']:.2f}" + (f" ({collapsed})" if collapsed else ""))
        rows.append([METHOD_NAMES[method], *cells])
    page += [markdown_table(["Method", *RULES.values()], rows)]

    page += ["**Rank correlation with the oracle**: Spearman correlation over the 100 combinations between each criterion "
             "(oriented so that higher is better) and the weighted F1 on target val, per transfer-method pair; mean over the "
             "six transfers per method and over all 18 pairs. DEV (old): as stored by the search, before the T12 correction.", ""]
    rows = []
    for method in [*METHODS, "all"]:
        frame = data.correlation[(data.correlation["method"] == method)
                                 & data.correlation["transfer"].isin(["mean over transfers", "mean over 18 pairs"])].set_index("criterion")
        rows.append([METHOD_NAMES.get(method, "All 18 pairs"), *(f"{frame.at[c, 'spearman']:.2f}" for c in CORRELATION_RULES)])
    page += [markdown_table(["Method", *CORRELATION_RULES.values()], rows)]

    page += ["**Learning rate.** Weighted F1 on target val (%), mean over all runs with this learning rate (all six "
             "transfers), and the share of collapsed runs. 3e-4 is combination 0 only.", ""]
    effects = data.parameters[(data.parameters["parameter"] == "learning_rate") & ~data.parameters["range"].str.startswith("Spearman")]
    rates = sorted(effects["range"].unique(), key=float)
    rows = []
    for method in METHODS:
        frame = effects[effects["method"] == method].set_index("range")
        rows.append([METHOD_NAMES[method], *(f"{pct(frame.at[r, 'target_val_weighted_f1_mean'])} ({frame.at[r, 'collapsed_share'] * 100:.0f} %)"
                                              for r in rates)])
    page += [markdown_table(["Method", *rates], rows)]
    spearman = data.parameters[data.parameters["range"].str.startswith("Spearman")]
    rows = []
    for method in METHODS:
        frame = spearman[spearman["method"] == method].set_index("parameter")
        rows.append([METHOD_NAMES[method], *(f"{frame.at[p, 'target_val_weighted_f1_mean']:.2f}"
                                              for p in ("learning_rate", "source_ce_weight", "alignment_weight", "ratio"))])
    page += ["Spearman correlation of each parameter with the weighted F1 on target val over the 98 random combinations, "
             "mean over the six transfers:", "",
             markdown_table(["Method", "Learning rate", "Source weight", "Alignment weight", "Alignment / source"], rows)]
    ranges = data.parameters[(data.parameters["method"] == "dsan") & data.parameters["parameter"].isin(["source_weight", "alignment_weight"])
                             & ~data.parameters["range"].str.startswith("Spearman")]
    rows = [[{"source_weight": "source weight", "alignment_weight": "LMMD weight"}[r.parameter],
             r.range.replace("10.0001", "10"), str(int(r.runs)), f"{r.collapsed_share * 100:.0f} %", f"{r.nonfinite_share * 100:.1f} %",
             pct(r.target_val_weighted_f1_mean)] for r in ranges.itertuples()]
    page += ["DSAN, all runs (all learning rates and transfers) by range of the source weight and of the LMMD weight: share "
             "of collapsed and of non-finite runs, mean weighted F1 on target val (%). Deep CORAL and DANN have no collapsed "
             "and no non-finite run in any range (`results/tables/T10_parameter_effects.csv`).", "",
             markdown_table(["Parameter", "Range", "Runs", "Collapsed", "Non-finite", "Target-val WF1"], rows)]

    random = data.dsan[data.dsan["origin"] == "random"]
    rows = []
    for name, mask in (("ratio ≤ AdaTime ratio (T7 ×1)", random["ratio_to_t7_limit"] <= 1),
                       ("AdaTime ratio < ratio ≤ 2 × (T7 ×2)", (random["ratio_to_t7_limit"] > 1) & (random["ratio_to_t7_limit"] <= 2)),
                       ("ratio > 2 × AdaTime ratio", random["ratio_to_t7_limit"] > 2)):
        part = random[mask]
        rows.append([name, str(len(part)), str(int(part["stable"].sum())),
                     f"{part['collapsed_transfers'].mean():.1f}" if len(part) else "–"])
    page += ["**DSAN stable range.** Random combinations (98) by the ratio LMMD weight / source weight, relative to the "
             "AdaTime ratio 0.848 (T7: no collapse at ×1, collapse from ×2); stable = no collapsed transfer and no "
             "non-finite run.", "",
             markdown_table(["Ratio", "Combinations", "Stable", "Mean collapsed transfers"], rows)]

    comb = data.comb[data.comb["transfer"].str.startswith("mean")].set_index("method")
    rows = []
    for method in METHODS:
        lr1 = data.comb[(data.comb["method"] == method) & ~data.comb["transfer"].str.startswith("mean")]["learning_rate_1"].iloc[0]
        cells = []
        for column in ("target_test_weighted_f1_diff", "oracle_diff", "source_test_weighted_f1_diff", "src_ce_diff"):
            mean, rest = comb.at[method, column].split(" ± ")
            sd, count = rest.split(" ")
            scale = 1 if column == "src_ce_diff" else 100
            cells.append(f"{signed(float(mean) * scale)} ± {float(sd) * scale:.{2 if scale == 1 else 1}f} {count}")
        rows.append([METHOD_NAMES[method], f"{lr1:g}", *cells])
    page += ["**Combination 1 against combination 0** (AdaTime learning rate against 3e-4, same loss weights), paired by "
             "transfer: mean ± SD of the six differences (points; SRC CE in nats), in brackets the transfers in which "
             "combination 1 is higher.", "",
             markdown_table(["Method", "Learning rate of comb. 1", "Target test WF1", "Target val WF1", "Source test WF1",
                             "SRC CE"], rows)]

    captions = [
        "Weighted F1 on target test of the combination each rule chooses; bars = mean over the six transfers, dots = the "
        "transfers. Top: one combination for the group; bottom: one per transfer. Grey: fixed references; full colour: "
        "label-free rules; light colour: few-shot; outlined: oracle on target val (upper bound).",
        "Spearman correlation of each criterion with the weighted F1 on target val over the 100 combinations, per "
        "transfer (dots) and mean over the transfers (black line).",
        "Weighted F1 on target val (mean over the six transfers) of every combination against its learning rate, source "
        "weight and alignment weight. Open circles: at least one collapsed transfer; diamonds: combinations 0 and 1.",
        "DSAN: number of collapsed transfers of every combination by source weight and LMMD weight, one panel per learning "
        "rate. Lines: the AdaTime ratio LMMD / source weight (solid, T7 ×1) and twice that ratio (dashed, T7 ×2).",
    ]
    for k, (path, caption) in enumerate(zip(figures, captions)):
        page += [f"**Figure {first_figure + k}.** {caption}", "", f"![Figure {first_figure + k}]({path})", ""]
    page += ["**Observations (hyperparameter search).** Only statements that follow directly from the T10 tables; one seed "
             "and one device, so differences of a few points are within the variation between seeds.", ""]
    page += [f"- {line}" for line in observations(data)] + [""]
    return page
