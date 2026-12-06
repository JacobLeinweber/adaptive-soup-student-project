"""Selection rule of run_hp_soup_experiment.py, checked without training.

The check against the real search uses results/hp_search/cross_dataset_seed52/criteria.csv
of this checkout, or the file named by HP_SEARCH_CRITERIA, and is skipped if neither exists.
"""
import csv
import math
import os
import tempfile
import unittest
from pathlib import Path

from make_hp_soup_tables import tables_dir, variants
from run_hp_soup_experiment import (
    CROSS_DATASET_TRANSFERS,
    DEFAULT_CRITERIA,
    METHODS,
    select_hyperparameters,
    tuned_root_name,
)

EXPECTED = {
    "src_ce": {"deep_coral": 48, "dann": 28, "dsan": 83},
    "dev_risk": {"deep_coral": 73, "dann": 33, "dsan": 13},
}
FIELDS = [
    "family", "method", "combination", "origin", "transfer", "learning_rate", "source_ce_weight",
    "alignment_weight", "nonfinite_training_loss", "nonfinite_outputs", "src_ce", "dev_risk",
]


def search_criteria() -> Path | None:
    for candidate in (os.environ.get("HP_SEARCH_CRITERIA"), DEFAULT_CRITERIA):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


def write_rows(path: Path, combinations: dict[int, dict]) -> None:
    """One row per method and transfer; `combinations` maps ID -> overrides (values per transfer allowed)."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for combination_id, spec in combinations.items():
            transfers = spec.get("transfers", [t.name for t in CROSS_DATASET_TRANSFERS])
            for method in METHODS:
                for index, transfer in enumerate(transfers):
                    def value(key, default):
                        item = spec.get(key, default)
                        return item[index] if isinstance(item, list) else item
                    writer.writerow({
                        "family": "cross_dataset", "method": method, "combination": combination_id,
                        "origin": "random", "transfer": transfer, "learning_rate": 0.001,
                        "source_ce_weight": 1.0, "alignment_weight": 1.0,
                        "nonfinite_training_loss": value("nonfinite_training_loss", "False"),
                        "nonfinite_outputs": "False",
                        "src_ce": value("src_ce", 1.0), "dev_risk": value("dev_risk", 1.0),
                    })


class SelectionRuleTests(unittest.TestCase):
    def select(self, combinations: dict[int, dict], criterion: str) -> dict[str, int]:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "criteria.csv"
            write_rows(path, combinations)
            return {m: v["combination"] for m, v in select_hyperparameters(path, criterion).items()}

    def test_criterion_chooses_the_column_and_the_smallest_mean(self):
        combinations = {
            1: {"src_ce": 0.5, "dev_risk": 3.0},
            2: {"src_ce": 0.9, "dev_risk": [-10.0, 1, 1, 1, 1, 1]},
        }
        self.assertEqual(set(self.select(combinations, "src_ce").values()), {1})
        self.assertEqual(set(self.select(combinations, "dev_risk").values()), {2})

    def test_incomplete_nonfinite_and_nan_combinations_are_skipped(self):
        six = [t.name for t in CROSS_DATASET_TRANSFERS]
        combinations = {
            1: {"dev_risk": -100.0, "transfers": six[:5]},
            2: {"dev_risk": [-100.0, 1, 1, 1, 1, 1], "nonfinite_training_loss": ["True", *["False"] * 5]},
            3: {"dev_risk": [math.nan, -100, -100, -100, -100, -100]},
            4: {"dev_risk": 0.0},
        }
        self.assertEqual(set(self.select(combinations, "dev_risk").values()), {4})

    def test_ties_go_to_the_lower_id(self):
        self.assertEqual(set(self.select({7: {"dev_risk": -1.0}, 3: {"dev_risk": -1.0}}, "dev_risk").values()), {3})

    def test_unknown_criterion_is_rejected(self):
        with self.assertRaises(ValueError):
            tuned_root_name("fst_ce")

    def test_result_folders(self):
        self.assertEqual(tuned_root_name("src_ce"), "hp_tuned")
        self.assertEqual(tuned_root_name("dev_risk"), "hp_tuned_dev_risk")
        root = Path("results")
        self.assertEqual(tables_dir(root, "hp_tuned"), root / "hp_tuned" / "tables")
        self.assertEqual(tables_dir(root, "hp_tuned_dev_risk"), root / "hp_tuned_dev_risk" / "tables")
        self.assertEqual(variants("hp_tuned_dev_risk")[1], "hp_tuned_dev_risk/deep_coral")


@unittest.skipIf(search_criteria() is None, "criteria.csv of the search not found (set HP_SEARCH_CRITERIA)")
class SearchSelectionTests(unittest.TestCase):
    def test_selected_combinations(self):
        for criterion, expected in EXPECTED.items():
            with self.subTest(criterion=criterion):
                selection = select_hyperparameters(search_criteria(), criterion)
                self.assertEqual({m: v["combination"] for m, v in selection.items()}, expected)
                for values in selection.values():
                    self.assertTrue(math.isfinite(values[f"mean_{criterion}"]))


if __name__ == "__main__":
    unittest.main()
