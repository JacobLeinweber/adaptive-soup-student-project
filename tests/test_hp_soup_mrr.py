import unittest

import numpy as np

from make_hp_soup_mrr import mean_reciprocal_rank


class MeanReciprocalRankTests(unittest.TestCase):
    def test_computes_reciprocal_true_class_ranks(self):
        logits = np.array([
            [0.1, 0.9, 0.3],
            [0.8, 0.4, 0.2],
        ])
        labels = np.array([2, 0])

        self.assertAlmostEqual(mean_reciprocal_rank(logits, labels), 0.75)

    def test_tied_logits_use_ascending_class_index(self):
        logits = np.array([[1.0, 1.0, 0.5]])

        self.assertAlmostEqual(mean_reciprocal_rank(logits, np.array([1])), 0.5)

    def test_rejects_non_finite_scores(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            mean_reciprocal_rank(np.array([[np.nan, 1.0]]), np.array([0]))


if __name__ == "__main__":
    unittest.main()
