"""Final result heatmap for the poster: all 12 transfers, F1 +- SD over seeds, MRR column, rows sorted by MRR.

Rows (all with the DEV hyperparameters 73 / 33 / 13 selected on the cross-dataset transfers):
    Source only     models/ (seed 52) and results/source_only/seed_<s>/
    Deep CORAL, DANN, DSAN, S-Epoch, S-Batch   results/hp_tuned_dev_risk/<variant>/seed_<s>/<transfer>/
                    (S-Epoch / S-Batch = uniform iterative soup, merged every epoch / mini-batch)
    S-Epoch tuned, S-Batch tuned   results/soup_hp_search_dev_risk/<combination>/<variant>/seed_<s>/<transfer>/,
                    the combination chosen label-free by DEV per frequency (tables/selection.json)
The end soup (S-End) is left out.

Cells: weighted F1 (%) on target test, mean +- SD over the seeds. MRR: per transfer the seed means rank the
rows (1 = best), the mean of 1/rank over all transfers shown. Rows are sorted by MRR, best on top.
Target labels are only used here, for the report; nothing is selected from these numbers.

Outputs (next to --out): final_heatmap_f1.pdf / .png and final_heatmap_f1.csv (all numbers of the figure).

Example:
    python make_final_heatmap.py --out results/poster
    python make_final_heatmap.py --out results/poster --allow-missing   # test with whatever is there
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from src.training.experiments import TRANSFERS
from src.training.train_transfer import ROOT
from src.training.utils import SEED
from uda.evaluation import score_baseline, score_run, true_labels
from uda.runs import SEEDS, source_only_dir

TEXT, TITLE = 24, 28
INK = "#191919"
VARIANT = {"epoch": "iterative_soup", "minibatch": "iterative_soup_minibatch"}
SHORT = {"PAMAP2": "PAMAP2", "RealWorld": "RW", "MHEALTH": "MHEALTH", "male": "m", "female": "f",
         "below30": "<30", "age30plus": "30+"}
FAMILY_NAME = {"cross_dataset": "Cross-dataset", "cross_gender": "Cross-gender", "cross_age": "Cross-age"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": TEXT, "text.color": INK, "xtick.color": INK,
                     "ytick.color": INK, "savefig.dpi": 300, "pdf.fonttype": 42})


def short_domain(name: str) -> str:
    """PAMAP2_male -> 'PAMAP2 m', RealWorld_below30 -> 'RW <30'."""
    return " ".join(SHORT.get(part, part) for part in name.split("_"))


def column_label(transfer) -> str:
    if transfer.family == "cross_dataset":
        return f"{short_domain(transfer.source)}\n→ {short_domain(transfer.target)}"
    dataset = SHORT.get(transfer.source.split("_")[0])
    a, b = (short_domain(x).split(" ", 1)[1] for x in (transfer.source, transfer.target))
    return f"{dataset}\n{a} → {b}"


def row_dirs(results: Path, frequency_choice: dict[str, str]) -> dict[str, callable]:
    tuned = results / "hp_tuned_dev_risk"
    rows = {
        "Source only": None,  # handled separately (seed 52 is the supplied checkpoint)
        "Deep CORAL": lambda t, s: tuned / "deep_coral" / f"seed_{s}" / t.name,
        "DANN": lambda t, s: tuned / "dann" / f"seed_{s}" / t.name,
        "DSAN": lambda t, s: tuned / "dsan" / f"seed_{s}" / t.name,
        "S-Epoch": lambda t, s: tuned / "iterative_soup" / f"seed_{s}" / t.name,
        "S-Batch": lambda t, s: tuned / "iterative_soup_minibatch" / f"seed_{s}" / t.name,
    }
    search = results / "soup_hp_search_dev_risk"
    for frequency, name in (("epoch", "S-Epoch tuned"), ("minibatch", "S-Batch tuned")):
        label = frequency_choice.get(frequency)
        if label:
            rows[name] = (lambda l, v: lambda t, s: search / l / v / f"seed_{s}" / t.name)(label, VARIANT[frequency])
    return rows


def collect(results: Path, seeds, allow_missing: bool):
    selection = results / "soup_hp_search_dev_risk" / "tables" / "selection.json"
    choice = {}
    if selection.is_file():
        chosen = json.loads(selection.read_text(encoding="utf-8"))["chosen"]
        choice = {f: chosen[f]["dev_risk"] for f in VARIANT if f in chosen}
    elif not allow_missing:
        raise SystemExit(f"{selection} is missing (needed for the tuned soups)")
    rows = row_dirs(results, choice)
    values, missing = {}, []
    for transfer in TRANSFERS:
        labels = true_labels(transfer)
        for name, folder in rows.items():
            per_seed = []
            for seed in seeds:
                if name == "Source only":
                    score = (score_baseline(transfer, labels) if seed == SEED
                             else score_run(source_only_dir(transfer, seed), transfer, labels))
                else:
                    path = folder(transfer, seed)
                    if not (path / "predictions" / "target_test.npz").is_file():
                        missing.append(str(path))
                        continue
                    score = score_run(path, transfer, labels)
                per_seed.append(score["target_test"]["weighted_f1"] * 100)
            values[name, transfer.name] = per_seed
    if missing and not allow_missing:
        raise SystemExit("Missing runs, no figure written (use --allow-missing for a test):\n" + "\n".join(missing))
    return list(rows), values, choice, missing


def reciprocal_ranks(means: dict[str, float]) -> dict[str, float]:
    """1 / rank per row, best = 1, ties share the best rank (as uda.composition.reciprocal_ranks)."""
    return {name: 1.0 / (1 + sum(other > own for other in means.values())) for name, own in means.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "poster")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--allow-missing", action="store_true",
                        help="test only: leave out cells without all seeds and rows/transfers without data")
    args = parser.parse_args()
    names, values, choice, missing = collect(args.results_dir, args.seeds, args.allow_missing)
    n = len(args.seeds)
    complete = lambda name, t: len(values.get((name, t), [])) == n
    names = [name for name in names if any(complete(name, t.name) for t in TRANSFERS)]
    transfers = [t for t in TRANSFERS if all(complete(name, t.name) for name in names)]
    if not transfers:
        raise SystemExit("No transfer has all seeds for every row")

    mean = {(r, t.name): float(np.mean(values[r, t.name])) for r in names for t in transfers}
    sd = {(r, t.name): float(np.std(values[r, t.name], ddof=1)) if n > 1 else 0.0 for r in names for t in transfers}
    rr = {t.name: reciprocal_ranks({r: mean[r, t.name] for r in names}) for t in transfers}
    mrr = {r: float(np.mean([rr[t.name][r] for t in transfers])) for r in names}
    order = sorted(names, key=lambda r: -mrr[r])

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "final_heatmap_f1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "transfer", "family", "seeds", "weighted_f1_mean", "weighted_f1_sd", "reciprocal_rank"])
        for r in order:
            for t in transfers:
                writer.writerow([r, t.name, t.family, n, f"{mean[r, t.name]:.4f}", f"{sd[r, t.name]:.4f}",
                                 f"{rr[t.name][r]:.4f}"])
            writer.writerow([r, "MRR", "", n, "", "", f"{mrr[r]:.4f}"])
        writer.writerow(["# tuned soups", json.dumps(choice), "", "", "", "", ""])

    m = np.array([[mean[r, t.name] for t in transfers] for r in order])
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#9dc8f7", "#257de0", "#0e3d7e"])
    width = 3.0 * len(transfers) + 6.5
    fig = plt.figure(figsize=(width, 1.55 * len(order) + 3.2))
    left, right = 4.6 / width, 2.6 / width
    ax = fig.add_axes([left, 0.02, 1 - left - right - 0.01, 0.82])
    ax.imshow(m, cmap=cmap, vmin=0, vmax=75, aspect="auto")
    for i, r in enumerate(order):
        for j, t in enumerate(transfers):
            v = m[i, j]
            ax.text(j, i, f"{v:.0f}\n±{sd[r, t.name]:.0f}", ha="center", va="center", fontsize=TEXT,
                    linespacing=1.0, color="white" if v > 42 else INK,
                    weight="bold" if v == m[:, j].max() else "normal")
    ax.set_xticks(range(len(transfers)), [column_label(t) for t in transfers], fontsize=TEXT - 2)
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(transfers)), minor=True)
    ax.set_yticks(np.arange(-.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", lw=4)
    ax.tick_params(which="minor", length=0)
    # family separators
    for j in range(1, len(transfers)):
        if transfers[j].family != transfers[j - 1].family:
            ax.axvline(j - .5, color=INK, lw=2.5)
    # MRR column
    ax2 = fig.add_axes([1 - right + 0.005, 0.02, right - 0.02, 0.82], sharey=ax)
    best = max(mrr.values())
    ax2.imshow(np.array([[mrr[r]] for r in order]), cmap=LinearSegmentedColormap.from_list(
        "grey", ["#f7f7f7", "#9c9c9c"]), vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(order):
        ax2.text(0, i, f"{mrr[r]:.2f}", ha="center", va="center", fontsize=TEXT,
                 weight="bold" if mrr[r] == best else "normal")
    ax2.set_xticks([0], ["MRR"])
    ax2.xaxis.tick_top()
    ax2.tick_params(which="both", length=0, labelleft=False)
    for s in ax2.spines.values():
        s.set_visible(False)
    fig.text(0.01, 0.99, "Weighted F1 (%) on the target, mean ± SD over "
             f"{n} seeds; rows sorted by mean reciprocal rank over {len(transfers)} transfers",
             fontsize=TITLE, weight="bold", ha="left", va="top")
    for ext in ("pdf", "png"):
        fig.savefig(args.out / f"final_heatmap_f1.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    left_out = [t.name for t in TRANSFERS if t not in transfers]
    print(f"rows: {order}\nMRR: { {r: round(mrr[r], 3) for r in order} }\ntransfers: {len(transfers)}"
          + (f"\nleft out (incomplete): {left_out}" if left_out else "")
          + (f"\nmissing runs: {len(missing)}" if missing else "")
          + f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
