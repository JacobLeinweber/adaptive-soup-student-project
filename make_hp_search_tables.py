"""Tables of the hyperparameter search (T10, cross-dataset, seed 52): selection by criteria, then scoring.

Three steps in a fixed order, as in make_sensitivity_tables.py:
    1. criteria   one row per run from criteria.csv and outputs.npz of the search: SRC (cross-entropy and macro-F1 on
                  source val), DEV in the version after T12 (cross-entropy, eta = 0 when all weights are equal;
                  computed from the weights and errors the search stored, domain classifier seed 52), FST (few-shot:
                  5 labelled target-val windows per class) and the oracle (weighted F1 on all of target val). The old
                  DEV (as stored by the search) is kept as dev_ce_adatime for reference.
    2. selection  per method, from the criteria table only: one combination for the whole cross-dataset group (the
                  criterion averaged over the six transfers; main variant) and one per transfer (additional variant).
                  Label-free: SRC and DEV. Few-shot: FST. Upper bound: oracle on target val. References: combination
                  0 (Stage-2 setting, LR 3e-4) and combination 1 (AdaTime hparams.py).
    3. scoring    only then target test is read, from report_only_target.csv, for the chosen combinations.
Further tables: Spearman correlation of every criterion with the oracle per transfer-method pair, the influence of
learning rate, source weight and alignment weight on target-val weighted F1 and on collapses, the stable range of
DSAN, and combination 1 against combination 0.

No combination is fixed here as the final choice.

Tables in results/tables/:
    T10_criteria.csv                criteria per run (no target-test column)
    T10_selection.csv               chosen combination per method, selection variant, criterion (and transfer)
    T10_selection_scores.csv        target-test (and target-val, source-test) scores of every chosen run
    T10_selection_summary.csv       mean over the transfers per method and criterion, gap to the oracle
    T10_rank_correlation.csv        Spearman with the oracle per pair, per method and over all pairs
    T10_parameter_effects.csv       target-val weighted F1, collapses and failures per parameter range
    T10_dsan_stability.csv          per DSAN combination: collapsed transfers, LMMD NaN steps, ratio to the T7 limit
    T10_comb1_vs_comb0.csv          AdaTime learning rate against 3e-4, paired by transfer

Example: python make_hp_search_tables.py
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.training.train_transfer import ROOT
from uda.data import check_output_dir, get_transfer, load_labeled
from uda.dev_audit import dev_value_guarded, weights_constant
from uda.hp_search import combinations, load_config

SEARCH = ROOT / "results" / "hp_search" / "cross_dataset_seed52"
CONFIG = ROOT / "configs" / "hp_search_cross_dataset.json"
TABLES = ROOT / "results" / "tables"
METHODS = ("deep_coral", "dann", "dsan")
COLLAPSE_WF1 = 0.2          # T7: weighted F1 on source test below 20 %
DSAN_T7_RATIO = 0.8482302689625306  # AdaTime ratio alignment / source weight of DSAN (T7 factor 1, no collapse)
# Criteria: column, higher is better, kind. Label-free first, then few-shot, then the oracle.
CRITERIA = {
    "src_ce": (False, "label-free"), "src_macro_f1": (True, "label-free"), "dev_ce": (False, "label-free"),
    "fst_ce": (False, "few-shot"), "fst_macro_f1": (True, "few-shot"), "oracle": (True, "oracle (upper bound)"),
}
REFERENCE_COMBINATIONS = {"combination_0": 0, "combination_1": 1}
REFERENCE_CRITERIA = ("dev_ce_adatime",)  # reported in the rank correlations only
SOURCE_WEIGHT_BINS = (0.1, 1.0, 2.5, 5.0, 7.5, 10.0001)
ALIGNMENT_WEIGHT_BINS = (0.0, 1.0, 2.5, 5.0, 7.5, 10.0001)
RATIO_BINS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 1000.0)


# ---------------------------------------------------------------- 1. criteria

def criteria_table(config: dict) -> pd.DataFrame:
    stored = pd.read_csv(SEARCH / "criteria.csv")
    rows = []
    labels = {}
    for row in stored.to_dict("records"):
        transfer = get_transfer(row["transfer"])
        if transfer.source not in labels:
            labels[transfer.source] = load_labeled(transfer.family, transfer.source)[1]["val"]  # source labels only
        with np.load(SEARCH / "runs" / f"c{row['combination']:03d}" / row["method"] / row["transfer"] / "outputs.npz") as out:
            weights, ce, pred = out["dev_weights"], out["source_val_ce"], out["y_pred_source_val"]
        dev_ce, eta_ce = dev_value_guarded(weights, ce)
        dev_01, _ = dev_value_guarded(weights, (pred != labels[transfer.source]).astype(np.float64))
        finite = bool(np.isfinite(weights).all())
        rows.append({
            "combination": row["combination"], "origin": row["origin"], "method": row["method"], "transfer": row["transfer"],
            "learning_rate": row["learning_rate"], "source_ce_weight": row["source_ce_weight"],
            "alignment_weight": row["alignment_weight"], "ratio": row["alignment_weight"] / row["source_ce_weight"],
            "src_ce": row["src_ce"], "src_macro_f1": row["src_macro_f1"], "dev_ce": dev_ce, "dev_eta": eta_ce,
            "dev_01": dev_01, "dev_ce_adatime": row["dev_risk"], "dev_weights_constant": finite and weights_constant(weights),
            "dev_weight_mean": row["dev_weight_mean"], "fst_ce": row["fst_ce"], "fst_macro_f1": row["fst_macro_f1"],
            "fst_weighted_f1": row["fst_weighted_f1"], "oracle": row["oracle_target_val_weighted_f1"],
            "oracle_macro_f1": row["oracle_target_val_macro_f1"], "source_test_weighted_f1": row["source_test_weighted_f1"],
            "collapsed": row["source_test_weighted_f1"] < COLLAPSE_WF1,
            "nonfinite": bool(row["nonfinite_training_loss"]) or bool(row["nonfinite_outputs"]),
            "lmmd_nan_steps": row["lmmd_nan_steps"] if row["method"] == "dsan" else math.nan})
    table = pd.DataFrame(rows).sort_values(["method", "transfer", "combination"]).reset_index(drop=True)
    expected = len(config["methods"]) * len(config["transfers"]) * len(combinations(config, config["methods"][0]))
    if len(table) != expected:
        raise SystemExit(f"criteria: {len(table)} runs, expected {expected}")
    return table


# ---------------------------------------------------------------- 2. selection (criteria table only)

def best(values: pd.Series, higher: bool) -> int:
    """Index of the best value; NaN counts as the worst; ties go to the smallest combination id."""
    score = (values if higher else -values).fillna(-np.inf)
    return int(score.idxmax())


def selection(criteria: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        pool = criteria[criteria["method"] == method]
        transfers = sorted(pool["transfer"].unique())
        for criterion, (higher, kind) in CRITERIA.items():
            wide = pool.pivot(index="combination", columns="transfer", values=criterion)
            group_value = wide.mean(axis=1, skipna=False)  # NaN if the criterion is missing for any transfer
            choice = best(group_value, higher)
            rows.append({"method": method, "selection": "group", "transfer": "all", "criterion": criterion, "kind": kind,
                         "combination": choice, "criterion_value": float(group_value[choice])})
            for transfer in transfers:
                choice = best(wide[transfer], higher)
                rows.append({"method": method, "selection": "per_transfer", "transfer": transfer, "criterion": criterion,
                             "kind": kind, "combination": choice, "criterion_value": float(wide.at[choice, transfer])})
        for name, combination in REFERENCE_COMBINATIONS.items():
            rows.append({"method": method, "selection": "fixed", "transfer": "all", "criterion": name, "kind": "reference",
                         "combination": combination, "criterion_value": math.nan})
    out = pd.DataFrame(rows)
    settings = criteria.drop_duplicates(["method", "combination"]).set_index(["method", "combination"])
    for column in ("origin", "learning_rate", "source_ce_weight", "alignment_weight"):
        out[column] = [settings.at[(m, c), column] for m, c in zip(out["method"], out["combination"])]
    return out


# ---------------------------------------------------------------- 3. scoring (target test read here only)

def scored(selected: pd.DataFrame, criteria: pd.DataFrame) -> pd.DataFrame:
    report = pd.read_csv(SEARCH / "report_only_target.csv")  # report only: the choices above are already made
    report = report.set_index(["combination", "method", "transfer"])
    info = criteria.set_index(["combination", "method", "transfer"])
    rows = []
    for row in selected.to_dict("records"):
        transfers = sorted(criteria.loc[criteria["method"] == row["method"], "transfer"].unique()) \
            if row["transfer"] == "all" else [row["transfer"]]
        for transfer in transfers:
            key = (row["combination"], row["method"], transfer)
            rows.append({**{k: row[k] for k in ("method", "selection", "criterion", "kind", "combination", "learning_rate",
                                                 "source_ce_weight", "alignment_weight")},
                         "transfer": transfer, "target_test_weighted_f1": report.at[key, "target_test_weighted_f1"],
                         "target_test_macro_f1": report.at[key, "target_test_macro_f1"],
                         "target_val_weighted_f1": info.at[key, "oracle"],
                         "source_test_weighted_f1": info.at[key, "source_test_weighted_f1"],
                         "collapsed": bool(info.at[key, "collapsed"])})
    return pd.DataFrame(rows)


def summary(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, variant, criterion), group in scores.groupby(["method", "selection", "criterion"], sort=False):
        rows.append({"method": method, "selection": variant, "criterion": criterion, "kind": group["kind"].iloc[0],
                     "n_transfers": len(group), "combinations": " ".join(str(c) for c in sorted(group["combination"].unique())),
                     "target_test_weighted_f1_mean": group["target_test_weighted_f1"].mean(),
                     "target_test_weighted_f1_sd": group["target_test_weighted_f1"].std(ddof=1),
                     "target_test_macro_f1_mean": group["target_test_macro_f1"].mean(),
                     "target_val_weighted_f1_mean": group["target_val_weighted_f1"].mean(),
                     "source_test_weighted_f1_mean": group["source_test_weighted_f1"].mean(),
                     "collapsed_transfers": int(group["collapsed"].sum())})
    out = pd.DataFrame(rows)
    # The two reference combinations count for both selection variants.
    fixed = out[out["selection"] == "fixed"]
    out = pd.concat([out[out["selection"] != "fixed"], fixed.assign(selection="group"), fixed.assign(selection="per_transfer")],
                    ignore_index=True)
    oracle = out[out["criterion"] == "oracle"].set_index(["method", "selection"])
    for metric in ("target_test_weighted_f1_mean", "target_test_macro_f1_mean"):
        out[f"{metric}_minus_oracle"] = [row[metric] - oracle.at[(row["method"], row["selection"]), metric]
                                         for row in out.to_dict("records")]
    means = []
    for (variant, criterion), group in out.groupby(["selection", "criterion"], sort=False):
        if len(group) != len(METHODS):
            continue
        means.append({"method": "mean of the methods", "selection": variant, "criterion": criterion, "kind": group["kind"].iloc[0],
                      "n_transfers": int(group["n_transfers"].sum()), "combinations": "",
                      **{column: group[column].mean() for column in out.columns if column.endswith(("_mean", "_minus_oracle"))},
                      "target_test_weighted_f1_sd": math.nan, "collapsed_transfers": int(group["collapsed_transfers"].sum())})
    order = {c: i for i, c in enumerate([*REFERENCE_COMBINATIONS, *CRITERIA])}
    out = pd.concat([out, pd.DataFrame(means)], ignore_index=True)
    out["_order"] = out["criterion"].map(order)
    out["_method"] = out["method"].map({m: i for i, m in enumerate([*METHODS, "mean of the methods"])})
    out["_selection"] = out["selection"].map({"group": 0, "per_transfer": 1})
    return out.sort_values(["_selection", "_method", "_order"]).drop(columns=["_order", "_method", "_selection"])


# ---------------------------------------------------------------- correlations, parameters, DSAN, comb 1 vs 0

def rank_correlation(criteria: pd.DataFrame) -> pd.DataFrame:
    """Spearman of every criterion (oriented: higher = better, NaN = worst) with the oracle, over the 100 combinations."""
    rows = []
    columns = {**{c: h for c, (h, _) in CRITERIA.items() if c != "oracle"}, "dev_ce_adatime": False, "dev_01": False}
    for method in METHODS:
        pool = criteria[criteria["method"] == method]
        for transfer, group in [*pool.groupby("transfer"), ("group mean", None)]:
            if group is None:
                wide = {c: pool.pivot(index="combination", columns="transfer", values=c).mean(axis=1, skipna=False)
                        for c in [*columns, "oracle"]}
                frame = pd.DataFrame(wide)
            else:
                frame = group.set_index("combination")
            for column, higher in columns.items():
                values = (frame[column] if higher else -frame[column]).fillna(-np.inf)
                rho = spearmanr(values.to_numpy(), frame["oracle"].to_numpy()).statistic
                rows.append({"method": method, "transfer": transfer, "criterion": column, "spearman": float(rho),
                             "n_combinations": len(frame), "n_not_computable": int(frame[column].isna().sum())})
    out = pd.DataFrame(rows)
    pairs = out[out["transfer"] != "group mean"]
    means = [{"method": method, "transfer": "mean over transfers", "criterion": criterion, "spearman": group["spearman"].mean(),
              "n_combinations": int(group["n_combinations"].iloc[0]), "n_not_computable": int(group["n_not_computable"].sum())}
             for (method, criterion), group in pairs.groupby(["method", "criterion"], sort=False)]
    means += [{"method": "all", "transfer": "mean over 18 pairs", "criterion": criterion, "spearman": group["spearman"].mean(),
               "n_combinations": int(group["n_combinations"].iloc[0]), "n_not_computable": int(group["n_not_computable"].sum())}
              for criterion, group in pairs.groupby("criterion", sort=False)]
    return pd.concat([out, pd.DataFrame(means)], ignore_index=True)


def parameter_effects(criteria: pd.DataFrame) -> pd.DataFrame:
    """Target-val weighted F1 (all runs of a range, all transfers), collapses and non-finite runs per parameter range."""
    data = criteria.assign(
        learning_rate_bin=criteria["learning_rate"].map(lambda v: f"{v:g}"),
        source_weight_bin=pd.cut(criteria["source_ce_weight"], SOURCE_WEIGHT_BINS, right=False),
        alignment_weight_bin=pd.cut(criteria["alignment_weight"], ALIGNMENT_WEIGHT_BINS, right=False),
        ratio_bin=pd.cut(criteria["ratio"], RATIO_BINS, right=False))
    rows = []
    for method in METHODS:
        pool = data[data["method"] == method]
        for parameter in ("learning_rate_bin", "source_weight_bin", "alignment_weight_bin", "ratio_bin"):
            for value, group in pool.groupby(parameter, sort=True, observed=True):  # ranges in ascending order
                rows.append({"method": method, "parameter": parameter.removesuffix("_bin"), "range": str(value),
                             "runs": len(group), "combinations": group["combination"].nunique(),
                             "target_val_weighted_f1_mean": group["oracle"].mean(),
                             "target_val_weighted_f1_median": group["oracle"].median(),
                             "target_val_weighted_f1_q25": group["oracle"].quantile(0.25),
                             "target_val_weighted_f1_q75": group["oracle"].quantile(0.75),
                             "collapsed_share": group["collapsed"].mean(), "nonfinite_share": group["nonfinite"].mean(),
                             "source_test_weighted_f1_median": group["source_test_weighted_f1"].median()})
        for parameter in ("learning_rate", "source_ce_weight", "alignment_weight", "ratio"):
            rho = [spearmanr(g[parameter], g["oracle"]).statistic for _, g in pool[pool["combination"] >= 2].groupby("transfer")]
            rows.append({"method": method, "parameter": parameter, "range": "Spearman with target-val WF1, mean over transfers",
                         "runs": int((pool["combination"] >= 2).sum()), "combinations": 98,
                         "target_val_weighted_f1_mean": float(np.mean(rho))})
    return pd.DataFrame(rows)


def dsan_stability(criteria: pd.DataFrame) -> pd.DataFrame:
    pool = criteria[criteria["method"] == "dsan"]
    rows = []
    for combination, group in pool.groupby("combination"):
        first = group.iloc[0]
        rows.append({"combination": combination, "origin": first["origin"], "learning_rate": first["learning_rate"],
                     "source_ce_weight": first["source_ce_weight"], "alignment_weight": first["alignment_weight"],
                     "ratio": first["ratio"], "ratio_to_t7_limit": first["ratio"] / DSAN_T7_RATIO,
                     "collapsed_transfers": int(group["collapsed"].sum()),
                     "transfers_with_lmmd_nan_steps": int((group["lmmd_nan_steps"] > 0).sum()),
                     "nonfinite_transfers": int(group["nonfinite"].sum()),
                     "stable": bool(group["collapsed"].sum() == 0 and group["nonfinite"].sum() == 0),
                     "target_val_weighted_f1_mean": group["oracle"].mean(),
                     "source_test_weighted_f1_min": group["source_test_weighted_f1"].min()})
    return pd.DataFrame(rows)


def comb1_vs_comb0(criteria: pd.DataFrame) -> pd.DataFrame:
    report = pd.read_csv(SEARCH / "report_only_target.csv")  # two fixed combinations, not a selection
    data = criteria.merge(report[["combination", "method", "transfer", "target_test_weighted_f1", "target_test_macro_f1"]],
                          on=["combination", "method", "transfer"])
    rows = []
    for method in METHODS:
        a = data[(data["method"] == method) & (data["combination"] == 1)].set_index("transfer")
        b = data[(data["method"] == method) & (data["combination"] == 0)].set_index("transfer")
        for transfer in a.index:
            rows.append({"method": method, "transfer": transfer, "learning_rate_1": a.at[transfer, "learning_rate"],
                         "learning_rate_0": b.at[transfer, "learning_rate"],
                         **{f"{metric}_diff": a.at[transfer, metric] - b.at[transfer, metric]
                            for metric in ("target_test_weighted_f1", "target_test_macro_f1", "oracle",
                                           "source_test_weighted_f1", "src_ce", "src_macro_f1")},
                         "target_test_weighted_f1_0": b.at[transfer, "target_test_weighted_f1"],
                         "target_test_weighted_f1_1": a.at[transfer, "target_test_weighted_f1"]})
    out = pd.DataFrame(rows)
    means = []
    for method, group in out.groupby("method", sort=False):
        row = {"method": method, "transfer": "mean ± SD over transfers (higher: count)"}
        for column in [c for c in out.columns if c.endswith("_diff")]:
            row[column] = f"{group[column].mean():.4f} ± {group[column].std(ddof=1):.4f} ({int((group[column] > 0).sum())}/{len(group)})"
        means.append(row)
    return pd.concat([out, pd.DataFrame(means)], ignore_index=True)


def main() -> None:
    tables = check_output_dir(TABLES)
    config = load_config(CONFIG)
    criteria = criteria_table(config)
    selected = selection(criteria)          # reads the criteria table only
    scores = scored(selected, criteria)     # target test is read from here on
    outputs = {"T10_criteria.csv": criteria, "T10_selection.csv": selected, "T10_selection_scores.csv": scores,
               "T10_selection_summary.csv": summary(scores), "T10_rank_correlation.csv": rank_correlation(criteria),
               "T10_parameter_effects.csv": parameter_effects(criteria), "T10_dsan_stability.csv": dsan_stability(criteria),
               "T10_comb1_vs_comb0.csv": comb1_vs_comb0(criteria)}
    for name, frame in outputs.items():
        frame.to_csv(tables / name, index=False, float_format="%.6g")
        print(f"Saved: {(tables / name).relative_to(ROOT)} ({len(frame)} rows)")


if __name__ == "__main__":
    main()
