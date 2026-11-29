"""Lightweight CLI and startup logging, available before scientific imports."""
from __future__ import annotations

import argparse
import importlib
import logging
import os
from pathlib import Path
import sys
import threading
from datetime import datetime
from time import perf_counter

from experiment_protocol import DEFAULT_SHOW_AT, validate_args

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
LOGGER = logging.getLogger("cifar10_feature_collision")


class ProgressFormatter(logging.Formatter):
    def format(self, record):
        if getattr(record, "console_summary", False):
            return record.getMessage()
        return super().format(record)


def configure_logging(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for handler in LOGGER.handlers[:]:
        LOGGER.removeHandler(handler)
        handler.close()
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    formatter = ProgressFormatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler()
    # Summary lines already print to stdout; only the file handler logs them.
    console.addFilter(lambda record: not getattr(record, "console_summary", False))
    for handler in (console, logging.FileHandler(out / "run.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)


def load_module(name: str, heartbeat_seconds: float = 15):
    started = perf_counter()
    LOGGER.info("Loading %s...", name)
    finished = threading.Event()

    def report_wait():
        while not finished.wait(heartbeat_seconds):
            LOGGER.info("Still loading %s (%.1fs elapsed); training has not started",
                        name, perf_counter() - started)

    reporter = threading.Thread(target=report_wait, daemon=True)
    reporter.start()
    try:
        module = importlib.import_module(name)
    finally:
        finished.set()
        reporter.join()
    LOGGER.info("Loaded %s in %.1fs", name, perf_counter() - started)
    return module


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clean-label feature-collision poisoning on a small CIFAR-10 subset.")
    p.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "cifar10"))
    p.add_argument("--output-dir", default=str(PROJECT_ROOT / ("outputs_finetune_" + datetime.now().strftime("%Y%m%d_%H%M%S"))))
    p.add_argument("--classes", nargs=4, type=int, default=[0, 1, 3, 5])
    p.add_argument("--target-class", type=int, default=3)
    p.add_argument("--base-class", type=int, default=5)
    p.add_argument("--per-class", type=int, default=500)
    p.add_argument("--val-per-class", type=int, default=50)
    p.add_argument("--epochs", type=int, default=30,
                   help="Maximum clean-training epochs; select a checkpoint using validation data.")
    p.add_argument("--baseline-only", action="store_true",
                   help="Save and evaluate the clean baseline without generating poisons or retraining.")
    p.add_argument("--clean-checkpoint", type=Path, default=None,
                   help="Reuse a saved clean_model.pt and its original split and targets, skipping clean training.")
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50,
                   help="Log every N training batches and poison iterations (default: 50).")
    snapshot_options = p.add_mutually_exclusive_group()
    snapshot_options.add_argument("--show-at", nargs="+", type=int, default=list(DEFAULT_SHOW_AT),
                                  help="Poison iterations to visualize (base and final are always included).")
    snapshot_options.add_argument("--snapshot-every", type=int, default=None,
                                  help="Use a regular snapshot interval instead of --show-at.")
    # Face-example pixel and feature scales differ from these raw CNN features.
    p.add_argument("--step-size", type=float, default=0.08)
    p.add_argument("--beta", type=float, default=10.0,
                   help="Weight on mean squared pixel change in [0, 1] (working example: 10).")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--embedding-activation", choices=["leaky_relu", "relu", "linear"], default="leaky_relu",
                   help="Penultimate embedding activation; leaky_relu uses negative slope 0.1.")
    # Retain this metadata field for saved checkpoints; scratch retraining is not supported.
    p.set_defaults(retrain_mode="finetune")
    p.add_argument("--finetune-lr", type=float, default=1e-4)
    p.add_argument("--finetune-epochs", type=int, default=20,
                   help="Maximum control fine-tuning epochs (default: 20); control validation selects the shared duration; the run stops if it selects epoch 0.")
    p.add_argument("--target-attempts", type=int, default=5,
                   help="Reserve this many batches of ten held-out target candidates before training.")
    p.add_argument("--seed", type=int, default=228)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    validate_args(args)
    configure_logging(Path(args.output_dir))
    LOGGER.info("Starting CIFAR-10 experiment (PID %d); Python: %s", os.getpid(), sys.executable)
    LOGGER.info("Progress log: %s", (Path(args.output_dir) / "run.log").resolve())
    try:
        for name in ("numpy", "torch", "torchvision"):
            load_module(name)
        experiment = load_module("cifar10_feature_collision")
        experiment.run(args)
    except KeyboardInterrupt:
        LOGGER.warning("Run interrupted")
        raise
    except Exception:
        LOGGER.exception("Experiment failed")
        raise


if __name__ == "__main__":
    main()
