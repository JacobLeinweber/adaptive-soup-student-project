import math
import unittest

import pandas as pd

from make_hp_soup_heatmaps import collapse_counts, complete_transfers, panel, reciprocal_ranks

MODELS = ("a", "b", "c")
TRANSFERS = ("t1", "t2", "t3")
SEEDS = (1, 2)


def runs_table(scores: dict, split: str = "target_test", metric: str = "weighted_f1") -> pd.DataFrame:
    """scores: (model, transfer) -> one score per seed (None = run missing)."""
    rows = [{"transfer": transfer, "seed": seed, "model": model, "split": split, metric: value}
            for (model, transfer), values in scores.items()
            for seed, value in zip(SEEDS, values) if value is not None]
    return pd.DataFrame(rows)


class MeanReciprocalRankTests(unittest.TestCase):
    def setUp(self):
        self.scores = {
            # t1: means a 0.9, b 0.5, c 0.1 -> ranks 1, 2, 3. b wins seed 1 alone; the rank uses the mean.
            ("a", "t1"): [0.8, 1.0], ("b", "t1"): [0.95, 0.05], ("c", "t1"): [0.1, 0.1],
            # t2: means a 0.2, b 0.8, c 0.5 -> ranks 3, 1, 2
            ("a", "t2"): [0.2, 0.2], ("b", "t2"): [0.7, 0.9], ("c", "t2"): [0.5, 0.5],
            # t3: c lacks seed 2, so t3 is not a common complete-seed transfer
            ("a", "t3"): [0.0, 0.0], ("b", "t3"): [0.0, 0.0], ("c", "t3"): [1.0, None],
        }

    def test_mrr_uses_seed_means_and_only_complete_transfers(self):
        result = panel(runs_table(self.scores), "target_test", "weighted_f1", MODELS, TRANSFERS, SEEDS)
        self.assertEqual(result.common, ["t1", "t2"])
        self.assertAlmostEqual(result.mrr["a"], (1 + 1 / 3) / 2)
        self.assertAlmostEqual(result.mrr["b"], (1 / 2 + 1) / 2)
        self.assertAlmostEqual(result.mrr["c"], (1 / 3 + 1 / 2) / 2)
        self.assertEqual(result.order, ["b", "a", "c"])
        self.assertAlmostEqual(result.means.loc["b", "t1"], 0.5)
        self.assertAlmostEqual(result.sds.loc["a", "t1"], math.sqrt(0.02))
        self.assertEqual(result.counts.loc["c", "t3"], 1)
        self.assertAlmostEqual(result.means.loc["c", "t3"], 1.0)  # shown in the cell, but not ranked

    def test_ties_share_the_best_rank(self):
        means = pd.DataFrame({"t1": [0.7, 0.7, 0.2]}, index=list(MODELS))
        self.assertEqual(list(reciprocal_ranks(means)["t1"]), [1.0, 1.0, 1 / 3])

    def test_non_finite_score_counts_as_missing(self):
        scores = dict(self.scores)
        scores["c", "t3"] = [1.0, 1.0]
        scores["a", "t2"] = [0.2, float("nan")]
        self.assertEqual(complete_transfers(runs_table(scores), "target_test", "weighted_f1", MODELS, TRANSFERS, SEEDS),
                         ["t1", "t3"])

    def test_no_complete_transfer_gives_no_mrr(self):
        scores = {key: [values[0], None] for key, values in self.scores.items()}
        result = panel(runs_table(scores), "target_test", "weighted_f1", MODELS, TRANSFERS, SEEDS)
        self.assertEqual(result.common, [])
        self.assertTrue(result.mrr.isna().all())

    def test_collapse_counts_source_test_below_threshold_only(self):
        scores = {("a", "t1"): [0.19, 0.20], ("b", "t1"): [0.9, 0.05]}
        table = collapse_counts(runs_table(scores, split="source_test"), ("a", "b"), ("t1",), SEEDS, threshold=0.20)
        counts = dict(zip(table["model"], table["n_collapsed"]))
        self.assertEqual(counts, {"a": 1, "b": 1})
        self.assertEqual(list(table["collapsed_seeds"]), ["1", "2"])


if __name__ == "__main__":
    unittest.main()
