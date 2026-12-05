"""Plot target-test weighted F1 by transfer for the tuned models and soups.

Reads results/tables/T9_summary_target_test.csv and writes
project_docs/figures/fig16_hp_tuned_weighted_f1_heatmap.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "results" / "tables" / "T9_summary_target_test.csv"
OUTPUT = ROOT / "project_docs" / "figures" / "fig16_hp_tuned_weighted_f1_heatmap.png"

VARIANTS = (
    ("baseline", "Baseline"),
    ("hp_tuned/deep_coral", "Deep CORAL"),
    ("hp_tuned/dann", "DANN"),
    ("hp_tuned/dsan", "DSAN"),
    ("hp_tuned/soup_final", "Final-checkpoint soup"),
    ("hp_tuned/iterative_soup", "Iterative soup (epoch)"),
    ("hp_tuned/iterative_soup_minibatch", "Iterative soup (mini-batch)"),
)
TRANSFERS = (
    ("PAMAP2_to_RealWorld", "PAMAP2\n→ RealWorld"),
    ("RealWorld_to_PAMAP2", "RealWorld\n→ PAMAP2"),
    ("PAMAP2_to_MHEALTH", "PAMAP2\n→ MHEALTH"),
    ("MHEALTH_to_PAMAP2", "MHEALTH\n→ PAMAP2"),
    ("RealWorld_to_MHEALTH", "RealWorld\n→ MHEALTH"),
    ("MHEALTH_to_RealWorld", "MHEALTH\n→ RealWorld"),
)


def build_heatmap(table_path: Path = TABLE, output_path: Path = OUTPUT) -> Path:
    if not table_path.is_file():
        raise FileNotFoundError(f"Summary table not found: {table_path}")
    summary = pd.read_csv(table_path)
    transfer_rows = summary[summary["scope"] == "transfer"]
    overall_rows = summary[(summary["scope"] == "group") & (summary["name"] == "cross_dataset")]
    expected_variants = {variant for variant, _ in VARIANTS}
    expected_transfers = {transfer for transfer, _ in TRANSFERS}
    if set(transfer_rows["variant"]) != expected_variants:
        raise ValueError("T9 summary does not contain the expected variants")
    if set(transfer_rows["name"]) != expected_transfers:
        raise ValueError("T9 summary does not contain the expected cross-dataset transfers")
    if len(overall_rows) != len(VARIANTS):
        raise ValueError("T9 summary must contain one cross-dataset overall row per variant")

    lookup = transfer_rows.set_index(["variant", "name"])
    overall = overall_rows.set_index("variant")
    means = np.array([
        [float(lookup.loc[(variant, transfer), "weighted_f1_mean"]) for transfer, _ in TRANSFERS]
        + [float(overall.loc[variant, "weighted_f1_mean"])]
        for variant, _ in VARIANTS
    ])
    sds = np.array([
        [float(lookup.loc[(variant, transfer), "weighted_f1_sd"]) for transfer, _ in TRANSFERS]
        + [float(overall.loc[variant, "weighted_f1_sd"])]
        for variant, _ in VARIANTS
    ])

    fig, ax = plt.subplots(figsize=(13.2, 5.2), constrained_layout=True)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    image = ax.imshow(means * 100, cmap="YlGnBu", vmin=0, vmax=70, aspect="auto")
    ax.set_xticks(
        range(len(TRANSFERS) + 1),
        [label for _, label in TRANSFERS] + ["Overall\n(all transfers)"],
        fontsize=9,
    )
    ax.set_yticks(range(len(VARIANTS)), [label for _, label in VARIANTS], fontsize=10)
    ax.set_title(
        "Target-test weighted F1 by model and transfer\n"
        "Cells show mean ± SD across seeds; overall averages transfers within each seed",
        fontsize=13,
        pad=14,
    )
    ax.set_xlabel("Domain transfer (last column: mean across six transfers)", labelpad=12)
    ax.set_ylabel("Model")
    ax.tick_params(length=0)

    for row in range(means.shape[0]):
        for column in range(means.shape[1]):
            mean = means[row, column] * 100
            sd = sds[row, column] * 100
            color = "white" if mean >= 42 else "#17212b"
            ax.text(
                column,
                row,
                f"{mean:.1f}%\n±{sd:.1f}",
                ha="center",
                va="center",
                color=color,
                fontsize=8.5,
                fontweight="bold" if column == len(TRANSFERS) else "normal",
            )
    ax.axvline(len(TRANSFERS) - 0.5, color="#55534e", linewidth=1.5)
    for boundary in np.arange(-0.5, len(VARIANTS), 1):
        ax.axhline(boundary, color="white", linewidth=1.2)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.9, pad=0.02)
    colorbar.set_label("Weighted F1 (%)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def main() -> None:
    print(f"Saved heatmap to {build_heatmap()}")


if __name__ == "__main__":
    main()
