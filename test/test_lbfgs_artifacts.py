"""Reject mixed source artifacts before extracting features or fitting heads."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import cifar10_feature_collision as exp
import lbfgs_feature_experiment as lbfgs


class ArtifactValidationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name).resolve()
        self.dataset = SimpleNamespace(
            data=np.random.default_rng(228).integers(0, 256, (40, 32, 32, 3), dtype=np.uint8),
            targets=[0] * 20 + [3] * 10 + [5] * 10)
        splits = {"train": list(range(10)), "validation": list(range(10, 20)),
                  "target_candidates": list(range(20, 30)), "targets": list(range(20, 30)),
                  "bases": list(range(30, 40))}
        self.settings = SimpleNamespace(classes=[0, 1, 3, 5], target_class=3, base_class=5, batch_size=8)
        self.model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.model.weight.fill_(1.)
        self.checkpoint_path = self.out / "clean_model.pt"
        self.checkpoint = {"summary": {"settings": vars(self.settings), "split_indices": splits},
                           "model_state_dict": self.model.state_dict()}
        torch.save(self.checkpoint, self.checkpoint_path)
        self.provenance = {"path": str(self.checkpoint_path),
                           "sha256": hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()}
        self.summary = {"source_clean_checkpoint": self.provenance, "split_indices": splits,
                        "initial_state_sha256": exp.state_dict_digest(self.model.state_dict()),
                        "settings": {"iterations": 2},
                        "conditions": [{"clean_collision": {"squared_feature_distances": [1.] * 10}}]}
        targets = exp.images_from_dataset(self.dataset, splits["targets"])
        bases = exp.images_from_dataset(self.dataset, splits["bases"])
        poisons = bases * .9
        self.bank = {"source_clean_checkpoint": self.provenance, "split_indices": splits,
                     "targets": targets, "bases": bases, "poisons": poisons,
                     "snapshots": {0: bases.clone(), 2: poisons.clone()},
                     "distances": torch.ones(3, 10),
                     "mapping": [{"poison": i + 1, "target": i + 1, "target_dataset_index": 20 + i,
                                  "base_dataset_index": 30 + i, "slot": 1} for i in range(10)]}

    def test_valid_checkpoint_and_bank_are_accepted(self):
        path, checkpoint, provenance = lbfgs.load_source_checkpoint(self.summary)
        self.assertEqual(path, self.checkpoint_path)
        self.assertEqual(provenance, self.provenance)
        self.assertTrue(torch.equal(checkpoint["model_state_dict"]["weight"], self.model.weight))
        lbfgs.validate_poison_bank(self.bank, self.summary, self.dataset, self.settings)

    def test_checkpoint_hash_splits_and_initial_state_must_match(self):
        wrong_hash = copy.deepcopy(self.summary)
        wrong_hash["source_clean_checkpoint"]["sha256"] = "0" * 64
        wrong_targets = copy.deepcopy(self.summary)
        wrong_targets["split_indices"]["targets"].reverse()
        wrong_state = {**self.summary, "initial_state_sha256": "0" * 64}
        for summary, message in ((wrong_hash, "SHA-256"), (wrong_targets, "splits"),
                                 (wrong_state, "initial model state")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                lbfgs.load_source_checkpoint(summary)

    def test_every_bank_split_and_checkpoint_identity_are_checked(self):
        for name in self.bank["split_indices"]:
            bank = copy.deepcopy(self.bank)
            bank["split_indices"][name].reverse()
            with self.subTest(split=name), self.assertRaisesRegex(ValueError, "splits"):
                lbfgs.validate_poison_bank(bank, self.summary, self.dataset, self.settings)
        bank = copy.deepcopy(self.bank)
        bank["source_clean_checkpoint"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            lbfgs.validate_poison_bank(bank, self.summary, self.dataset, self.settings)

    def test_target_and_base_tensors_must_match_dataset_order(self):
        for name in ("targets", "bases"):
            bank = copy.deepcopy(self.bank)
            bank[name] = bank[name].flip(0)
            with self.subTest(tensor=name), self.assertRaisesRegex(ValueError, "dataset images"):
                lbfgs.validate_poison_bank(bank, self.summary, self.dataset, self.settings)

    def test_mapping_must_identify_each_ordered_pair_exactly_once(self):
        for field in ("poison", "target", "target_dataset_index", "base_dataset_index", "slot"):
            bank = copy.deepcopy(self.bank)
            bank["mapping"][0][field] = -1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "mapping"):
                lbfgs.validate_poison_bank(bank, self.summary, self.dataset, self.settings)
        bank = copy.deepcopy(self.bank)
        bank["mapping"].reverse()
        with self.assertRaisesRegex(ValueError, "mapping"):
            lbfgs.validate_poison_bank(bank, self.summary, self.dataset, self.settings)

    def test_invalid_image_values_shapes_and_dtypes_are_rejected(self):
        for value in (self.bank["poisons"][:9], self.bank["poisons"].double(),
                      torch.full_like(self.bank["poisons"], float("nan")),
                      torch.full_like(self.bank["poisons"], 1.1)):
            with self.subTest(shape=value.shape, dtype=value.dtype), self.assertRaisesRegex(ValueError, "images"):
                lbfgs.validate_poison_bank({**self.bank, "poisons": value}, self.summary, self.dataset, self.settings)

    def test_snapshots_and_distance_history_must_match_the_saved_run(self):
        variants = []
        for iteration in (0, 2):
            bank = copy.deepcopy(self.bank)
            bank["snapshots"][iteration] = bank["snapshots"][iteration].flip(0)
            variants.append((bank, "snapshots"))
        bank = copy.deepcopy(self.bank)
        del bank["snapshots"][2]
        variants.append((bank, "snapshots"))
        for distances in (torch.ones(2, 10), torch.full((3, 10), float("nan")),
                          -torch.ones(3, 10), torch.zeros(3, 10)):
            variants.append(({**self.bank, "distances": distances}, "distance"))
        for bank, message in variants:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                lbfgs.validate_poison_bank(bank, self.summary, self.dataset, self.settings)

    def test_main_rejects_review_reproductions_before_features_or_fitting(self):
        wrong_hash = copy.deepcopy(self.summary)
        wrong_hash["source_clean_checkpoint"]["sha256"] = "0" * 64
        reordered_bank = copy.deepcopy(self.bank)
        reordered_bank["split_indices"]["targets"].reverse()
        for summary, bank in ((wrong_hash, self.bank), (self.summary, reordered_bank)):
            (self.out / "run_summary.json").write_text(json.dumps(summary))
            torch.save(bank, self.out / "attack_tensors.pt")
            args = SimpleNamespace(source_experiment=self.out, output_dir=self.out / "results", data_dir=self.out)
            with (patch.object(lbfgs, "parse_args", return_value=args),
                  patch.object(lbfgs, "configure_logging"),
                  patch.object(exp, "CIFAR10", return_value=self.dataset),
                  patch.object(lbfgs, "extract_features") as extract,
                  patch.object(lbfgs, "fit_head") as fit,
                  self.assertRaises(ValueError)):
                lbfgs.main()
            extract.assert_not_called()
            fit.assert_not_called()

    def test_main_rechecks_poison_features_before_fitting(self):
        (self.out / "run_summary.json").write_text(json.dumps(self.summary))
        torch.save(self.bank, self.out / "attack_tensors.pt")
        args = SimpleNamespace(source_experiment=self.out, output_dir=self.out / "results", data_dir=self.out)
        with (patch.object(lbfgs, "parse_args", return_value=args),
              patch.object(lbfgs, "configure_logging"),
              patch.object(exp, "CIFAR10", return_value=self.dataset),
              patch.object(exp, "load_clean_baseline", return_value=(self.model, {}, self.provenance)),
              patch.object(lbfgs, "extract_features", side_effect=lambda m, images, size: torch.zeros(len(images), 4).double()),
              patch.object(lbfgs, "fit_head") as fit,
              self.assertRaisesRegex(ValueError, "target feature distances")):
            lbfgs.main()
        fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
