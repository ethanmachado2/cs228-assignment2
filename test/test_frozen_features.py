"""Frozen parameters, BatchNorm buffers, and ten-base data separation."""
import unittest

import torch

import cifar10_feature_collision as experiment
from frozen_feature_experiment import extractor_state, select_bases


class FrozenFeatureTests(unittest.TestCase):
    def test_only_classifier_changes_and_feature_collisions_are_preserved(self):
        experiment.seed_everything(228)
        clean = experiment.SmallCIFARNet(4).eval()
        initial = {name: value.clone() for name, value in clean.state_dict().items()}
        x, y = torch.rand(8, 3, 32, 32), torch.arange(8) % 4
        with torch.no_grad():
            original_features = clean(x)[1]
        model = experiment.train_model(x, y, 4, 2, 4, 1e-4, torch.device("cpu"),
                                       328, initial_state=initial, freeze_extractor=True).eval()
        self.assertEqual(model.training_summary["trainable_parameters"], 128 * 4 + 4)
        self.assertTrue(model.training_summary["freeze_extractor"])
        for name, value in extractor_state(initial).items():
            self.assertTrue(torch.equal(value, model.state_dict()[name]), name)
        self.assertFalse(torch.equal(initial["classifier.weight"], model.classifier.weight))
        self.assertFalse(torch.equal(initial["classifier.bias"], model.classifier.bias))
        for name, parameter in model.named_parameters():
            self.assertEqual(parameter.requires_grad, name.startswith("classifier."), name)
        with torch.no_grad():
            final_features = model(x)[1]
        self.assertTrue(torch.equal(original_features, final_features))
        # Freezing parameters must still permit gradients with respect to pixels.
        _, gradient = experiment.feature_distance_gradient(model, x[:2], final_features[2:4])
        self.assertGreater(gradient.abs().sum().item(), 0)
        for name, value in initial.items():
            self.assertTrue(torch.equal(value, clean.state_dict()[name]), name)

    def test_frozen_random_extractor_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "requires a clean checkpoint"):
            experiment.train_model(torch.rand(4, 3, 32, 32), torch.arange(4),
                                   4, 1, 4, 1e-4, torch.device("cpu"), 328,
                                   freeze_extractor=True)

    def test_exactly_ten_original_bases_are_distinct_and_held_out(self):
        labels = [5] * 100 + [3] * 100
        splits = {"train": list(range(20)), "validation": list(range(20, 30)),
                  "bases": list(range(30, 40)), "targets": list(range(100, 110)),
                  "target_candidates": list(range(100, 150))}
        bases = select_bases(labels, splits, 5)
        self.assertEqual(bases, splits["bases"])
        self.assertEqual(len(bases), 10)
        self.assertEqual(len(set(bases)), 10)
        self.assertTrue(all(labels[i] == 5 for i in bases))
        for invalid in (bases[:9], bases + [40], bases[:9] + [bases[0]]):
            with self.assertRaisesRegex(ValueError, "exactly ten distinct"):
                select_bases(labels, {**splits, "bases": invalid}, 5)
        for name in ("train", "validation", "target_candidates", "targets"):
            overlapping = {**splits, name: splits[name] + [30]}
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "overlap"):
                select_bases(labels, overlapping, 5)


if __name__ == "__main__":
    unittest.main()
