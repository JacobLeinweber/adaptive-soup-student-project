import unittest

import torch

from run_iterative_soup import (
    DomainDiscriminator,
    normalize_weights,
    train_minibatch_soup,
    weighted_average_state_dicts,
)
from src.training.model import SelfHARCNN


class IterativeSoupTests(unittest.TestCase):
    def test_weighted_average_normalizes_nonuniform_weights(self):
        states = [
            {"weight": torch.tensor([1.0]), "counter": torch.tensor(2, dtype=torch.int64)},
            {"weight": torch.tensor([3.0]), "counter": torch.tensor(4, dtype=torch.int64)},
            {"weight": torch.tensor([7.0]), "counter": torch.tensor(6, dtype=torch.int64)},
        ]

        soup = weighted_average_state_dicts(states, [1.0, 1.0, 2.0])

        self.assertAlmostEqual(soup["weight"].item(), 4.5)
        self.assertEqual(soup["counter"].item(), 2)

    def test_zero_weight_is_allowed_but_all_zero_or_negative_weights_are_rejected(self):
        self.assertEqual(normalize_weights([0.0, 2.0, 2.0]), [0.0, 0.5, 0.5])
        with self.assertRaises(ValueError):
            normalize_weights([0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            normalize_weights([1.0, -1.0, 1.0])

    def test_state_dict_count_must_match_weight_count(self):
        with self.assertRaisesRegex(ValueError, "match"):
            weighted_average_state_dicts([{"weight": torch.tensor([1.0])}], [1.0, 1.0, 1.0])

    def test_minibatch_mode_merges_once_per_batch_and_broadcasts_soup(self):
        torch.manual_seed(7)
        models = [SelfHARCNN((150, 18), 2) for _ in range(3)]
        discriminator = DomainDiscriminator(96)
        optimizers = [torch.optim.Adam(model.parameters(), lr=1e-4) for model in models]
        opt_disc = torch.optim.Adam(discriminator.parameters(), lr=1e-4)
        hyperparameters = {
            method: {"learning_rate": 1e-4, "source_ce_weight": 1.0, "alignment_weight": 0.1}
            for method in ("deep_coral", "dann", "dsan")
        }

        history = train_minibatch_soup(
            models,
            discriminator,
            optimizers,
            opt_disc,
            torch.randn(4, 150, 18).numpy(),
            torch.tensor([0, 1, 0, 1]).numpy(),
            torch.randn(4, 150, 18).numpy(),
            hyperparameters,
            [1.0, 1.0, 1.0],
            epochs=1,
            batch_size=2,
            seed=7,
            device=torch.device("cpu"),
        )

        self.assertEqual(history[0]["steps"], 2)
        self.assertEqual(history[0]["merges"], 2)
        first_state = models[0].state_dict()
        for model in models[1:]:
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(first_state[key], value), key)


if __name__ == "__main__":
    unittest.main()
