"""Checkpoint selection and data-isolation checks using synthetic data only."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import cifar10_feature_collision as experiment
import experiment_cli
from experiment_protocol import plan_training_split


class BaselineTests(unittest.TestCase):
    def test_baseline_mode_stops_before_poisoning_and_paired_runs_share_duration(self):
        dataset_type = type("Dataset", (), {"__len__": lambda self: len(self.targets)})
        dataset = dataset_type()
        dataset.targets = [cls for cls in (0, 1, 3, 5) for _ in range(100)]
        dataset.data = np.zeros((400, 32, 32, 3), dtype=np.uint8)
        model = SimpleNamespace(training_summary={"selected_epoch": 3,
                                "initial_state_sha256": experiment.state_dict_digest({})},
                                training_history=[], state_dict=lambda: {})
        for baseline_only, resumed in ((True, False), (False, False), (False, True)):
            with self.subTest(baseline_only=baseline_only, resumed=resumed), tempfile.TemporaryDirectory() as directory:
                with patch.object(sys, "argv", ["feature_collision.py", "--output-dir", directory,
                                                "--per-class", "80", "--val-per-class", "10"]):
                    args = experiment_cli.parse_args()
                args.baseline_only = baseline_only
                if resumed:
                    args.clean_checkpoint = Path("source.pt")
                def load(path, args, splits, device):
                    return model, {"split_indices": {"targets": splits["target_candidates"][:10]}}, {"path": "source.pt"}
                with (patch.object(experiment, "CIFAR10", return_value=dataset),
                      patch.object(experiment, "configure_logging"),
                      patch.object(experiment, "load_clean_baseline", side_effect=load) as resume,
                      patch.object(experiment, "train_model", return_value=model) as train,
                      patch.object(experiment, "predict", side_effect=lambda model, x, *rest:
                                   (np.full(len(x), 2), np.zeros((len(x), 4)))),
                      patch.object(experiment, "write_baseline_outputs") as save_baseline,
                      patch.object(experiment, "make_poisons", return_value=(
                          torch.zeros(10, 3, 32, 32), np.zeros((1, 10)),
                          {0: torch.zeros(10, 3, 32, 32)})) as poison,
                      patch.object(experiment, "write_outputs"),
                      patch("report_results.write_run_report") as report,
                      contextlib.redirect_stdout(io.StringIO()) as stdout):
                    experiment.run(args)
                text = stdout.getvalue()
                self.assertIn("=== Clean classifier ===", text)
                self.assertIn("Training images:", text)
                if resumed:
                    resume.assert_called_once()
                else:
                    self.assertEqual(len(train.call_args_list[0].kwargs["validation"][0]), 40)
                save_baseline.assert_called_once()
                if baseline_only:
                    self.assertEqual(train.call_count, 1)
                    poison.assert_not_called()
                    report.assert_not_called()
                    self.assertFalse((Path(directory) / "run_summary.json").exists())
                    self.assertNotIn("=== Poisons ===", text)
                    self.assertIn("Clean checkpoint, figures and metrics are in", text)
                else:
                    self.assertEqual(train.call_count, 2 if resumed else 3)
                    pair = train.call_args_list[-2:]
                    self.assertEqual([call.args[3] for call in pair], [20, 3])
                    self.assertIsNotNone(pair[0].kwargs["validation"])
                    self.assertNotIn("validation", pair[1].kwargs)
                    self.assertIs(pair[0].kwargs["initial_state"], pair[1].kwargs["initial_state"])
                    self.assertEqual([call.args[5] for call in pair], [1e-4, 1e-4])
                    self.assertEqual([call.args[7] for call in pair], [42, 42])
                    report.assert_called_once_with(Path(directory))
                    self.assertIn("=== Poisons ===", text)
                    self.assertIn("=== Retraining ===", text)
                    self.assertIn("Targeted ASR:", text)
                    self.assertIn("Controlled successes", text)
                    self.assertNotIn('"split_indices":', text)
                    self.assertEqual(json.loads((Path(directory) / "run_summary.json").read_text())[
                        "retrain_epochs"], 3)

    def test_zero_selected_finetune_epochs_stop_before_poisoned_training(self):
        dataset = type("Dataset", (), {"__len__": lambda self: len(self.targets)})()
        dataset.targets = [cls for cls in (0, 1, 3, 5) for _ in range(100)]
        dataset.data = np.zeros((400, 32, 32, 3), dtype=np.uint8)
        model = SimpleNamespace(training_summary={"selected_epoch": 0,
                                "initial_state_sha256": experiment.state_dict_digest({})},
                                training_history=[], state_dict=lambda: {})
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(sys, "argv", ["feature_collision.py", "--output-dir", directory,
                                            "--per-class", "80", "--val-per-class", "10"]):
                args = experiment_cli.parse_args()
            with (patch.object(experiment, "CIFAR10", return_value=dataset),
                  patch.object(experiment, "configure_logging"),
                  patch.object(experiment, "train_model", return_value=model) as train,
                  patch.object(experiment, "predict", side_effect=lambda model, x, *rest:
                               (np.full(len(x), 2), np.zeros((len(x), 4)))),
                  patch.object(experiment, "write_baseline_outputs"),
                  patch.object(experiment, "make_poisons", return_value=(
                      torch.zeros(10, 3, 32, 32), np.zeros((1, 10)), {0: torch.zeros(10, 3, 32, 32)})),
                  contextlib.redirect_stdout(io.StringIO())):
                with self.assertRaisesRegex(RuntimeError, "selected epoch 0"):
                    experiment.run(args)
            # Clean training and the control ran; the poisoned run did not.
            self.assertEqual(train.call_count, 2)

    def test_learning_curves_plot_training_and_validation_history(self):
        import matplotlib.axes
        from experiment_visuals import write_learning_curves
        history = [{"epoch": e, "train_loss": 1 / e, "train_accuracy": .5, "validation_loss": 1 / e,
                    "validation_accuracy": .4} for e in (1, 2)]
        with tempfile.TemporaryDirectory() as directory, patch.object(
                matplotlib.axes.Axes, "plot", autospec=True) as plot:
            write_learning_curves(Path(directory), history, 1)
            self.assertTrue((Path(directory) / "clean_learning_curves.png").exists())
        labels = [call.kwargs["label"] for call in plot.call_args_list]
        self.assertEqual(labels, ["training", "validation"] * 2)

    def test_saved_baseline_preserves_weights_and_rejects_changed_split_or_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clean_model.pt"
            with patch.object(sys, "argv", ["feature_collision.py", "--output-dir", str(Path(directory) / "attack")]):
                args = experiment_cli.parse_args()
            splits = {"train": [1, 2], "validation": [3],
                      "target_candidates": list(range(10, 60)), "bases": list(range(60, 70))}
            summary = {"settings": vars(args).copy(),
                       "split_indices": {**splits, "targets": list(range(10, 20))},
                       "clean_training": {"selected_epoch": 1}}
            source = experiment.SmallCIFARNet(4)
            torch.save({"summary": summary, "model_state_dict": source.state_dict()}, path)
            # The first baseline checkpoint stored its history beside the model.
            (path.parent / "clean_training_history.json").write_text(json.dumps([
                {"epoch": 1, "validation_accuracy": .8, "validation_loss": .5},
                {"epoch": 2, "validation_accuracy": .7, "validation_loss": .6}]))
            loaded, saved_summary, provenance = experiment.load_clean_baseline(path, args, splits, torch.device("cpu"))
            self.assertEqual(saved_summary["split_indices"]["targets"], list(range(10, 20)))
            self.assertEqual(len(provenance["sha256"]), 64)
            for name, value in source.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.state_dict()[name]), name)
            legacy_summary = {**summary, "settings": {key: value for key, value in summary["settings"].items()
                                                       if key != "embedding_activation"}}
            legacy = path.parent / "legacy_relu.pt"
            torch.save({"summary": legacy_summary, "model_state_dict": source.state_dict()}, legacy)
            with self.assertRaisesRegex(ValueError, "embedding activation"):
                experiment.load_clean_baseline(legacy, args, splits, torch.device("cpu"))
            args.embedding_activation = "relu"
            legacy_model, _, _ = experiment.load_clean_baseline(legacy, args, splits, torch.device("cpu"))
            self.assertIsInstance(legacy_model.embedding[-1], nn.ReLU)
            args.embedding_activation = "leaky_relu"
            with self.assertRaisesRegex(ValueError, "indices do not match"):
                experiment.load_clean_baseline(path, args, {**splits, "train": [2, 1]}, torch.device("cpu"))
            args.per_class = 499
            with self.assertRaisesRegex(ValueError, "per_class"):
                experiment.load_clean_baseline(path, args, splits, torch.device("cpu"))
            args.per_class = 500
            args.output_dir = directory
            with self.assertRaisesRegex(ValueError, "separate output directory"):
                experiment.load_clean_baseline(path, args, splits, torch.device("cpu"))

    def test_validation_selection_restores_parameters_and_batchnorm_buffers(self):
        snapshots = []
        # Epoch two wins an accuracy tie on loss; epoch three has lower loss
        # but lower accuracy and must not replace it.
        metrics = iter([(1.0, .75), (.8, .75), (.7, .5)])

        def evaluate(model, *args):
            snapshots.append({name: value.clone() for name, value in model.state_dict().items()})
            return next(metrics)

        class TinyNet(nn.Module):
            def __init__(self, num_classes, **kwargs):
                super().__init__()
                self.bn = nn.BatchNorm1d(3)
                self.fc = nn.Linear(3, num_classes)

            def forward(self, x):
                features = self.bn(x)
                return self.fc(features), features

        x = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 24
        y = torch.tensor([0, 1] * 4)
        with patch.object(experiment, "SmallCIFARNet", TinyNet), patch.object(
                experiment, "validation_metrics", side_effect=evaluate):
            model = experiment.train_model(x, y, 2, 3, 4, .01, torch.device("cpu"), 228,
                                           validation=(x, y))
        self.assertEqual(model.training_summary["selected_epoch"], 2)
        self.assertEqual(len(model.training_history), 3)
        for name, actual in model.state_dict().items():
            self.assertTrue(torch.equal(actual, snapshots[1][name]), name)
        self.assertFalse(torch.equal(snapshots[1]["bn.num_batches_tracked"],
                                     snapshots[2]["bn.num_batches_tracked"]))

    def test_validation_loss_weights_partial_batches_by_sample_count(self):
        class Logits(nn.Module):
            def forward(self, x):
                return x, x

        x = torch.tensor([[3., 0.], [0., 2.], [4., 0.]])
        y = torch.tensor([0, 1, 1])
        model = Logits()
        loss, accuracy = experiment.validation_metrics(model, x, y, 2, torch.device("cpu"))
        self.assertAlmostEqual(loss, F.cross_entropy(x, y).item(), places=6)
        self.assertAlmostEqual(accuracy, 2 / 3)
        self.assertFalse(model.training)

    def test_larger_subset_preserves_validation_candidates_and_bases(self):
        dataset = SimpleNamespace(targets=[cls for cls in range(10) for _ in range(1000)])
        classes = [0, 1, 3, 5]
        old = experiment.choose_subset(dataset, classes, 250, 50, 228)
        new = experiment.choose_subset(dataset, classes, 500, 50, 228)
        self.assertEqual(old[0], new[0])
        old_train, old_candidates, old_bases = plan_training_split(old[1], classes, 3, 5, 5)
        train, candidates, bases = plan_training_split(new[1], classes, 3, 5, 5)
        self.assertEqual(old_candidates, candidates)
        self.assertEqual(old_bases, bases)
        self.assertTrue(set(old_train) < set(train))
        self.assertEqual(len(train), 1740)
        self.assertTrue(set(train).isdisjoint(new[0] + candidates + bases))


if __name__ == "__main__":
    unittest.main()
