"""Startup regressions without scientific dependencies or dataset downloads."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import experiment_cli as cli


class StartupTests(unittest.TestCase):
    def test_baseline_defaults_and_mode(self):
        with patch.object(sys, 'argv', ['feature_collision.py', '--baseline-only']):
            args = cli.parse_args()
        self.assertEqual((args.per_class, args.epochs), (500, 30))
        self.assertTrue(args.baseline_only)
        self.assertEqual(args.embedding_activation, 'leaky_relu')
        self.assertEqual(args.retrain_mode, 'finetune')
        self.assertEqual((args.finetune_epochs, args.finetune_lr), (20, 1e-4))
        self.assertTrue(Path(args.output_dir).name.startswith('outputs_finetune_'))

    def tearDown(self):
        for handler in cli.LOGGER.handlers[:]:
            cli.LOGGER.removeHandler(handler)
            handler.close()

    def test_both_entrypoints_show_help_without_importing_dependencies(self):
        for script in ('feature_collision.py', 'cifar10_feature_collision.py'):
            with self.subTest(script=script):
                result = subprocess.run([sys.executable, str(cli.HERE / script), '--help'],
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('--log-every', result.stdout)
                self.assertNotIn('Loading torch', result.stderr)

    def test_slow_import_has_heartbeat(self):
        sentinel = object()

        def slow_import(name):
            threading.Event().wait(.06)
            return sentinel

        with patch.object(cli.importlib, 'import_module', side_effect=slow_import):
            with self.assertLogs(cli.LOGGER, level='INFO') as captured:
                self.assertIs(cli.load_module('slow_dependency', heartbeat_seconds=.01), sentinel)
        messages = '\n'.join(captured.output)
        self.assertIn('Loading slow_dependency', messages)
        self.assertIn('Still loading slow_dependency', messages)
        self.assertIn('Loaded slow_dependency', messages)

    def test_file_and_console_logs_exist_before_first_dependency(self):
        with tempfile.TemporaryDirectory(prefix='cifar-startup-test-') as directory:
            log = Path(directory) / 'run.log'
            run_calls = []

            def load(name):
                self.assertIn('Starting CIFAR-10 experiment', log.read_text())
                return SimpleNamespace(run=lambda args: run_calls.append(args))

            console = io.StringIO()
            with patch.object(sys, 'argv', ['feature_collision.py', '--output-dir', directory]):
                with patch.object(cli, 'load_module', side_effect=load) as loader:
                    with contextlib.redirect_stderr(console):
                        cli.main()
            self.assertEqual([call.args[0] for call in loader.call_args_list],
                             ['numpy', 'torch', 'torchvision', 'cifar10_feature_collision'])
            self.assertEqual(len(run_calls), 1)
            self.assertIn('Starting CIFAR-10 experiment', console.getvalue())

    def test_import_failure_is_saved_to_log(self):
        with tempfile.TemporaryDirectory(prefix='cifar-startup-error-') as directory:
            with patch.object(sys, 'argv', ['feature_collision.py', '--output-dir', directory]):
                with patch.object(cli, 'load_module', side_effect=ImportError('missing dependency')):
                    with contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(ImportError):
                            cli.main()
            self.assertIn('missing dependency', (Path(directory) / 'run.log').read_text())


if __name__ == '__main__':
    unittest.main()
