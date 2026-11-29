"""Gradient and warm-start checks on synthetic tensors, without downloads."""
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

import cifar10_feature_collision as experiment


class FineTuningTests(unittest.TestCase):
    def test_negative_embedding_features_keep_input_gradients_and_feed_classifier(self):
        experiment.seed_everything(228)
        model = experiment.SmallCIFARNet(4).eval()
        self.assertIsInstance(model.embedding[-1], nn.LeakyReLU)
        self.assertEqual(model.embedding[-1].negative_slope, .1)
        with torch.no_grad():
            model.embedding[1].bias.fill_(-100)
        x = torch.rand(2, 3, 32, 32, requires_grad=True)
        received = []
        hook = model.classifier.register_forward_pre_hook(lambda module, args: received.append(args[0]))
        _, features = model(x)
        hook.remove()
        self.assertEqual(features.shape, (2, 128))
        self.assertIs(received[0], features)
        self.assertTrue((features < 0).all())
        grad = torch.autograd.grad(features.sum(), x)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()), 0)
        relu_model = experiment.SmallCIFARNet(4, embedding_activation="relu").eval()
        relu_model.load_state_dict(model.state_dict())
        _, relu_features = relu_model(x)
        relu_grad = torch.autograd.grad(relu_features.sum(), x)[0]
        self.assertEqual(float(relu_grad.abs().sum()), 0)

    def test_finetuning_copies_clean_state_updates_all_layers_and_uses_identical_order(self):
        experiment.seed_everything(228)
        clean = experiment.SmallCIFARNet(4)
        initial = {name: value.clone() for name, value in clean.state_dict().items()}
        x, y = torch.rand(8, 3, 32, 32), torch.arange(8) % 4
        device = torch.device("cpu")
        kwargs = dict(num_classes=4, epochs=1, batch_size=4, lr=1e-4, device=device,
                      seed=328, initial_state=initial)
        control = experiment.train_model(x, y, **kwargs)
        paired = experiment.train_model(x, y, **kwargs)
        digest = experiment.state_dict_digest(initial)
        for model in (control, paired):
            self.assertEqual(model.training_summary["initial_state_sha256"], digest)
            self.assertTrue(all(p.requires_grad for p in model.parameters()))
            for name in ("features.0.weight", "embedding.1.weight", "classifier.weight"):
                self.assertFalse(torch.equal(model.state_dict()[name], initial[name]), name)
        for name, value in initial.items():
            self.assertTrue(torch.equal(value, clean.state_dict()[name]), name)
            self.assertNotEqual(value.data_ptr(), control.state_dict()[name].data_ptr())
            self.assertTrue(torch.equal(control.state_dict()[name], paired.state_dict()[name]), name)

    def test_control_validation_can_select_zero_epochs_and_poison_restores_same_state(self):
        experiment.seed_everything(228)
        source = experiment.SmallCIFARNet(4)
        initial = {name: value.clone() for name, value in source.state_dict().items()}
        x, y = torch.rand(8, 3, 32, 32), torch.arange(8) % 4
        with patch.object(experiment, "validation_metrics", side_effect=[(.5, .8), (.8, .7), (.9, .6)]):
            control = experiment.train_model(x, y, 4, 2, 4, 1e-4, torch.device("cpu"), 328,
                                             validation=(x, y), initial_state=initial)
        self.assertEqual(control.training_summary["selected_epoch"], 0)
        poison = experiment.train_model(x, y, 4, 0, 4, 1e-4, torch.device("cpu"), 328, initial_state=initial)
        for model in (control, poison):
            for name, value in initial.items():
                self.assertTrue(torch.equal(value, model.state_dict()[name]), name)


if __name__ == "__main__":
    unittest.main()
