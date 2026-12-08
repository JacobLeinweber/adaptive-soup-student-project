import unittest

from uda.soup_hp import REFERENCE_LABEL, combination_label, combinations, scaled_hyperparameters

BASE = {
    "deep_coral": {"learning_rate": 1e-3, "source_ce_weight": 3.9, "alignment_weight": 0.4},
    "dann": {"learning_rate": 1e-3, "source_ce_weight": 2.3, "alignment_weight": 0.6},
    "dsan": {"learning_rate": 5e-3, "source_ce_weight": 5.5, "alignment_weight": 3.25},
}


class SoupHpTests(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(combination_label("w_2-2-2", 1.0, 1.0), REFERENCE_LABEL)
        self.assertEqual(combination_label("w_3-2-1", 0.5, 2.0), "w_3-2-1__lr0.5_al2")

    def test_scaling_changes_only_lr_and_alignment_and_keeps_the_base(self):
        scaled = scaled_hyperparameters(BASE, 2.0, 0.5)
        self.assertAlmostEqual(scaled["dsan"]["learning_rate"], 1e-2)
        self.assertAlmostEqual(scaled["dann"]["alignment_weight"], 0.3)
        self.assertEqual(scaled["deep_coral"]["source_ce_weight"], 3.9)
        self.assertEqual(BASE["dsan"]["learning_rate"], 5e-3)
        with self.assertRaises(ValueError):
            scaled_hyperparameters(BASE, 0.0, 1.0)

    def test_default_grid_has_27_combinations_with_reference(self):
        points = {"w_2-2-2": [1 / 3] * 3, "w_c2_0.294-0.370-0.337": [0.294, 0.370, 0.337], "w_3-2-1": [0.5, 1 / 3, 1 / 6]}
        grid = combinations(points, BASE)
        self.assertEqual(len(grid), 27)
        self.assertIn(REFERENCE_LABEL, grid)
        self.assertEqual(grid[REFERENCE_LABEL]["hyperparameters"], BASE)


class FamilySuffixTests(unittest.TestCase):
    def test_cross_dataset_keeps_the_old_names_and_other_families_get_their_own(self):
        from make_hp_soup_tables import family_suffix, tables_dir
        from pathlib import Path
        from src.training.experiments import TRANSFERS
        cross = [t for t in TRANSFERS if t.family == "cross_dataset"]
        other = [t for t in TRANSFERS if t.family != "cross_dataset"]
        self.assertEqual(family_suffix(cross), "")
        self.assertEqual(family_suffix(other), "_cross_age_cross_gender")
        root = Path("results")
        self.assertEqual(tables_dir(root, "hp_tuned_dev_risk", cross), root / "hp_tuned_dev_risk" / "tables")
        self.assertEqual(tables_dir(root, "hp_tuned_dev_risk", other),
                         root / "hp_tuned_dev_risk" / "tables_cross_age_cross_gender")


if __name__ == "__main__":
    unittest.main()
