"""Compute target-test MRR from checkpoints and plot the model/transfer heatmap.

MRR is computed from descending class logits. Equal logits are ordered by class index.
The overall value averages transfer MRRs within each seed, then summarizes across seeds.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from make_hp_soup_heatmap import ROOT, TRANSFERS, VARIANTS
from src.training.experiments import TRANSFERS as ALL_TRANSFERS, Transfer
from src.training.model import SelfHARCNN
from src.training.train_transfer import ROOT as REPO_ROOT
from uda.data import load_label_map, load_labeled
from uda.runs import SEEDS, source_only_dir

RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
SUMMARY_PATH = TABLES / "T9_mrr_summary_target_test.csv"
OUTPUT_PATH = ROOT / "project_docs" / "figures" / "fig17_hp_tuned_mrr_heatmap.png"
METHOD_VARIANTS = tuple(variant for variant, _ in VARIANTS)
TRANSFER_NAMES = tuple(transfer for transfer, _ in TRANSFERS)
SELECTED_TRANSFERS = tuple(t for t in ALL_TRANSFERS if t.name in TRANSFER_NAMES)


def run_dir(results_root: Path, variant: str, transfer: Transfer, seed: int) -> Path:
    if variant == "baseline":
        return source_only_dir(transfer, seed)
    return results_root / variant / f"seed_{seed}" / transfer.name


def mean_reciprocal_rank(logits: np.ndarray, labels: np.ndarray) -> float:
    """Mean reciprocal true-class rank; ties are broken by ascending class index."""
    logits = np.asarray(logits)
    labels = np.asarray(labels, dtype=np.int64)
    if logits.ndim != 2 or labels.ndim != 1 or logits.shape[0] != labels.shape[0]:
        raise ValueError(f"Expected logits (n, classes) and labels (n,), got {logits.shape}, {labels.shape}")
    if not np.isfinite(logits).all():
        raise ValueError("Cannot compute MRR from non-finite logits")
    if len(labels) and (labels.min() < 0 or labels.max() >= logits.shape[1]):
        raise ValueError("Target label is outside the model's class range")
    target_scores = logits[np.arange(len(labels)), labels]
    classes = np.arange(logits.shape[1])
    ranks = 1 + (logits > target_scores[:, None]).sum(axis=1)
    ranks += ((logits == target_scores[:, None]) & (classes[None, :] < labels[:, None])).sum(axis=1)
    return float(np.mean(1.0 / ranks)) if len(labels) else float("nan")


def checkpoint_logits(checkpoint: Path, x: np.ndarray, num_classes: int) -> np.ndarray:
    model = SelfHARCNN((150, 18), num_classes)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    batches = []
    with torch.no_grad():
        for start in range(0, len(x), 512):
            batch = torch.as_tensor(x[start:start + 512], dtype=torch.float32)
            batches.append(model(batch).cpu().numpy())
    return np.concatenate(batches) if batches else np.empty((0, num_classes), dtype=np.float32)


def summarize(per_run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for transfer in SELECTED_TRANSFERS:
        for variant in METHOD_VARIANTS:
            values = per_run[(per_run["transfer"] == transfer.name) & (per_run["variant"] == variant)]["mrr"]
            rows.append({
                "scope": "transfer", "family": transfer.family, "name": transfer.name, "variant": variant,
                "n_transfers": 1, "n_seeds": len(values),
                "mrr_mean": float(values.mean()), "mrr_sd": float(values.std(ddof=1)),
            })
    for variant in METHOD_VARIANTS:
        by_seed = per_run[per_run["variant"] == variant].groupby("seed")["mrr"].mean()
        rows.append({
            "scope": "group", "family": "cross_dataset", "name": "cross_dataset", "variant": variant,
            "n_transfers": len(SELECTED_TRANSFERS), "n_seeds": len(by_seed),
            "mrr_mean": float(by_seed.mean()), "mrr_sd": float(by_seed.std(ddof=1)),
        })
    return pd.DataFrame(rows)


def save_heatmap(summary: pd.DataFrame, output_path: Path = OUTPUT_PATH) -> Path:
    transfer_rows = summary[summary["scope"] == "transfer"].set_index(["variant", "name"])
    overall_rows = summary[(summary["scope"] == "group") & (summary["name"] == "cross_dataset")].set_index("variant")
    means = np.array([
        [transfer_rows.loc[(variant, transfer), "mrr_mean"] for transfer in TRANSFER_NAMES]
        + [overall_rows.loc[variant, "mrr_mean"]]
        for variant in METHOD_VARIANTS
    ])
    sds = np.array([
        [transfer_rows.loc[(variant, transfer), "mrr_sd"] for transfer in TRANSFER_NAMES]
        + [overall_rows.loc[variant, "mrr_sd"]]
        for variant in METHOD_VARIANTS
    ])

    fig, ax = plt.subplots(figsize=(13.2, 5.2), constrained_layout=True)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    image = ax.imshow(means, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(
        range(len(TRANSFERS) + 1),
        [label for _, label in TRANSFERS] + ["Overall\n(all transfers)"],
        fontsize=9,
    )
    ax.set_yticks(range(len(VARIANTS)), [label for _, label in VARIANTS], fontsize=10)
    ax.set_title(
        "Target-test mean reciprocal rank by model and transfer\n"
        "Cells show mean ± SD across seeds; overall averages transfers within each seed",
        fontsize=13,
        pad=14,
    )
    ax.set_xlabel("Domain transfer (last column: mean across six transfers)", labelpad=12)
    ax.set_ylabel("Model")
    ax.tick_params(length=0)

    for row in range(means.shape[0]):
        for column in range(means.shape[1]):
            mean, sd = means[row, column], sds[row, column]
            ax.text(
                column,
                row,
                f"{mean:.3f}\n±{sd:.3f}",
                ha="center",
                va="center",
                color="white" if mean >= 0.58 else "#17212b",
                fontsize=8.5,
                fontweight="bold" if column == len(TRANSFERS) else "normal",
            )
    ax.axvline(len(TRANSFERS) - 0.5, color="#55534e", linewidth=1.5)
    for boundary in np.arange(-0.5, len(VARIANTS), 1):
        ax.axhline(boundary, color="white", linewidth=1.2)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.9, pad=0.02)
    colorbar.set_label("Mean reciprocal rank (0–1)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def main() -> None:
    missing = [
        run_dir(RESULTS, variant, transfer, seed) / "model_last.pt"
        for transfer in SELECTED_TRANSFERS for seed in SEEDS for variant in METHOD_VARIANTS
        if not (run_dir(RESULTS, variant, transfer, seed) / "model_last.pt").is_file()
    ]
    if missing:
        raise FileNotFoundError("Cannot calculate MRR; missing checkpoints:\n" + "\n".join(map(str, missing)))

    per_run = []
    for transfer in SELECTED_TRANSFERS:
        features, labels_by_split, metadata = load_labeled(transfer.family, transfer.target)
        expected_label_map = load_label_map(transfer)
        if metadata["label_map"] != expected_label_map:
            raise ValueError(f"Target label map does not match the checkpoint: {transfer.name}")
        labels = np.asarray(labels_by_split["test"], dtype=np.int64)
        for seed in SEEDS:
            for variant in METHOD_VARIANTS:
                checkpoint = run_dir(RESULTS, variant, transfer, seed) / "model_last.pt"
                logits = checkpoint_logits(checkpoint, features["test"], len(expected_label_map))
                per_run.append({
                    "family": transfer.family,
                    "transfer": transfer.name,
                    "seed": seed,
                    "variant": variant,
                    "mrr": mean_reciprocal_rank(logits, labels),
                })
        print(f"Scored MRR for {transfer.name}", flush=True)

    summary = summarize(pd.DataFrame(per_run))
    TABLES.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False, float_format="%.6f")
    image_path = save_heatmap(summary)
    print(f"Saved MRR summary to {SUMMARY_PATH.relative_to(REPO_ROOT)}")
    print(f"Saved MRR heatmap to {image_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
