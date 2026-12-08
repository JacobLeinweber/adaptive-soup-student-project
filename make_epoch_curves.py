"""Epoch curves: weighted F1 on target test after every training epoch, one panel per transfer.

Reads the train_log.csv of runs made with --epoch-eval (columns of uda/epoch_eval.py) below
<root>/hp_tuned_dev_risk/<variant>/seed_<s>/<transfer>/ for every --root (several roots may be given, e.g. the
cross-dataset rerun and the cross-gender/cross-age run; for a run found in more than one root the first root wins).

Figure (3 x 4 panels, ordered cross-dataset, cross-gender, cross-age):
    one line per model (Deep CORAL, DANN, DSAN, S-Epoch, S-Batch): mean over seeds, band = +- SD over seeds
    dashed line: Source only (the start model of every run), mean +- SD over the same seeds
Outputs next to --out: epoch_curves_f1.pdf / .png and epoch_curves.csv (all plotted numbers, plus the label-free
columns eval_src_ce and eval_im_score as seed means).

Example:
    python make_epoch_curves.py --root results/epoch_curves results --out results/epoch_curves/figures
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.training.experiments import TRANSFERS
from src.training.utils import SEED
from uda.evaluation import score_baseline, score_run, true_labels
from uda.runs import source_only_dir

VARIANTS = {"deep_coral": "Deep CORAL", "dann": "DANN", "dsan": "DSAN",
            "iterative_soup": "S-Epoch", "iterative_soup_minibatch": "S-Batch"}
COLOR = {"deep_coral": "#257de0", "dann": "#f47230", "dsan": "#00b894",
         "iterative_soup": "#9b7bf0", "iterative_soup_minibatch": "#191919"}
COLUMNS = ("eval_target_test_weighted_f1", "eval_target_test_macro_f1", "eval_src_ce", "eval_im_score")
FAMILY = {"cross_dataset": "Cross-dataset", "cross_gender": "Cross-gender", "cross_age": "Cross-age"}
SHORT = {"PAMAP2": "P2", "RealWorld": "RW", "MHEALTH": "MH", "male": "M", "female": "F",
         "below30": "30-", "age30plus": "30+"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "savefig.dpi": 200, "pdf.fonttype": 42})


def short(name: str) -> str:
    return " ".join(SHORT.get(p, p) for p in name.split("_"))


def title(transfer) -> str:
    if transfer.family == "cross_dataset":
        return f"{FAMILY[transfer.family]} / {short(transfer.source)} → {short(transfer.target)}"
    dataset = SHORT[transfer.source.split("_")[0]]
    a, b = (short(x).split(" ", 1)[1] for x in (transfer.source, transfer.target))
    return f"{FAMILY[transfer.family]} / {dataset} {a} → {b}"


def read_logs(roots: list[Path], tuned_dir: str):
    """variant -> transfer -> seed -> {column: array over epochs}."""
    data = {}
    for root in roots:
        for variant in VARIANTS:
            for log in sorted((root / tuned_dir / variant).glob("seed_*/*/train_log.csv")):
                with log.open(encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                if not rows or COLUMNS[0] not in rows[0]:
                    continue
                transfer, seed = log.parent.name, int(log.parent.parent.name.removeprefix("seed_"))
                data.setdefault(variant, {}).setdefault(transfer, {}).setdefault(
                    seed, {c: np.array([float(r[c]) for r in rows]) for c in COLUMNS})
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, nargs="+", required=True)
    parser.add_argument("--tuned-dir", default="hp_tuned_dev_risk")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = read_logs(args.root, args.tuned_dir)
    if not data:
        raise SystemExit("No train_log.csv with epoch columns found")
    order = ["cross_dataset", "cross_gender", "cross_age"]
    transfers = sorted([t for t in TRANSFERS if any(t.name in d for d in data.values())],
                       key=lambda t: (order.index(t.family), TRANSFERS.index(t)))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    ncols = 4
    nrows = int(np.ceil(len(transfers) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.9 * nrows), sharey=True, squeeze=False)
    for ax, transfer in zip(axes.flat, transfers):
        labels = true_labels(transfer)
        seeds_all = sorted({s for d in data.values() for s in d.get(transfer.name, {})})
        base = [100 * (score_baseline(transfer, labels) if s == SEED else
                       score_run(source_only_dir(transfer, s), transfer, labels))["target_test"]["weighted_f1"]
                for s in seeds_all]
        epochs_max = 1
        for variant, by_transfer in data.items():
            runs = by_transfer.get(transfer.name)
            if not runs:
                continue
            epochs = min(len(r[COLUMNS[0]]) for r in runs.values())
            epochs_max = max(epochs_max, epochs)
            values = np.array([r[COLUMNS[0]][:epochs] for r in runs.values()]) * 100
            mean = values.mean(0)
            sd = values.std(0, ddof=1) if len(values) > 1 else np.zeros(epochs)
            x = np.arange(1, epochs + 1)
            ax.plot(x, mean, color=COLOR[variant], lw=1.6, marker=".", ms=3, label=VARIANTS[variant])
            ax.fill_between(x, mean - sd, mean + sd, color=COLOR[variant], alpha=0.15, lw=0)
            label_free = {c: np.array([r[c][:epochs] for r in runs.values()]).mean(0) for c in COLUMNS[1:]}
            for e in range(epochs):
                rows.append({"transfer": transfer.name, "family": transfer.family, "variant": variant,
                             "epoch": e + 1, "seeds": len(runs), "weighted_f1_mean": f"{mean[e]:.3f}",
                             "weighted_f1_sd": f"{sd[e]:.3f}",
                             **{f"{c}_mean": f"{label_free[c][e]:.5f}" for c in COLUMNS[1:]}})
        b_mean, b_sd = float(np.mean(base)), float(np.std(base, ddof=1)) if len(base) > 1 else 0.0
        ax.axhline(b_mean, color="#d62728", ls="--", lw=1.6, label="Source only")
        ax.axhspan(b_mean - b_sd, b_mean + b_sd, color="#d62728", alpha=0.10, lw=0)
        rows.append({"transfer": transfer.name, "family": transfer.family, "variant": "source_only", "epoch": 0,
                     "seeds": len(base), "weighted_f1_mean": f"{b_mean:.3f}", "weighted_f1_sd": f"{b_sd:.3f}"})
        ax.set_title(title(transfer), fontsize=11)
        ax.set_xlim(0, epochs_max + 1)
        ax.set_xticks(range(0, epochs_max + 1, 6))
        ax.set_ylim(0, 100)
        ax.grid(color="#eeeeee")
        ax.set_xlabel("Epoch")
        if ax in axes[:, 0]:
            ax.set_ylabel("Weighted F1 (%)")
    for ax in axes.flat[len(transfers):]:
        ax.set_visible(False)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=True)
    fig.suptitle("Target test / weighted F1 after every epoch (mean ± seed SD), hyperparameters 73 / 33 / 13",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    for ext in ("pdf", "png"):
        fig.savefig(args.out / f"epoch_curves_f1.{ext}", facecolor="white")
    plt.close(fig)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (args.out / "epoch_curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(transfers)} transfers, variants {list(data)}; written to {args.out}")


if __name__ == "__main__":
    main()
