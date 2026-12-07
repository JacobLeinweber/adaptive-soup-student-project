import unittest

import numpy as np

from uda.composition import (
    UNIFORM_LABEL,
    aggregate_weights,
    information_maximization,
    normalize_scores,
    select_most_stable,
    sixths_to_weights,
    weight_grid,
    weight_label,
)


class WeightGridTests(unittest.TestCase):
    def test_grid_has_ten_points_without_zero_and_uniform_first(self):
        grid = weight_grid()
        self.assertEqual(len(grid), 10)
        self.assertEqual(len(set(grid)), 10)
        self.assertEqual(grid[0], (2, 2, 2))
        for point in grid:
            self.assertEqual(sum(point), 6)
            self.assertTrue(all(share >= 1 for share in point))

    def test_labels(self):
        self.assertEqual(weight_label(sixths_to_weights((2, 2, 2))), UNIFORM_LABEL)
        self.assertEqual(weight_label(sixths_to_weights((4, 1, 1))), "w_4-1-1")
        self.assertEqual(weight_label([0.41, 0.31, 0.28]), "w_c2_0.410-0.310-0.280")


class InformationMaximizationTests(unittest.TestCase):
    def test_collapsed_model_scores_zero_and_confident_diverse_model_scores_log_k(self):
        collapsed = np.tile([30.0, 0.0, 0.0], (6, 1))
        diverse = np.array([[30.0, 0, 0], [0, 30.0, 0], [0, 0, 30.0]] * 2)
        self.assertAlmostEqual(information_maximization(collapsed)["im_score"], 0.0, places=3)
        self.assertAlmostEqual(information_maximization(diverse)["im_score"], np.log(3), places=3)

    def test_score_is_never_negative(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            self.assertGreaterEqual(information_maximization(rng.normal(size=(50, 5)))["im_score"], -1e-12)


class CompositionTests(unittest.TestCase):
    def test_normalize_and_all_zero_fallback(self):
        np.testing.assert_allclose(normalize_scores([1.0, 1.0, 2.0]), [0.25, 0.25, 0.5])
        np.testing.assert_allclose(normalize_scores([0.0, 0.0, 0.0]), [1 / 3] * 3)

    def test_median_aggregation_sums_to_one(self):
        weights = aggregate_weights([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [0.2, 0.2, 0.6]])
        self.assertAlmostEqual(sum(weights), 1.0)
        np.testing.assert_allclose(weights, np.array([0.4, 0.3, 0.2]) / 0.9)

    def test_most_stable_point_wins_over_best_on_one_transfer(self):
        # Lower is better. "a" is best on T1 only and last on T2 and T3 (MRR 0.56); "b" is never worse than
        # second (MRR 0.67); uniform 0.61.
        criterion = {
            "T1": {"a": 1.0, "b": 2.0, "w_2-2-2": 3.0},
            "T2": {"a": 9.0, "b": 2.0, "w_2-2-2": 1.0},
            "T3": {"a": 9.0, "b": 1.0, "w_2-2-2": 3.0},
        }
        chosen, summary = select_most_stable(criterion, lower_is_better=True)
        self.assertEqual(chosen, "b")
        self.assertAlmostEqual(summary["b"]["mrr"], (0.5 + 0.5 + 1) / 3)
        self.assertAlmostEqual(summary["a"]["worst_reciprocal_rank"], 1 / 3)

    def test_nan_ranks_last_and_ties_prefer_uniform(self):
        chosen, summary = select_most_stable({"T1": {"x": 1.0, "w_2-2-2": 1.0, "y": float("nan")}}, True)
        self.assertEqual(chosen, "w_2-2-2")
        self.assertAlmostEqual(summary["y"]["mrr"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
