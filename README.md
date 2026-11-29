# CS228 Assignment 2

This repository contains the CIFAR-10 clean-label feature-collision
experiments for CS228. The active experiments compare:

1. A clean baseline model.
2. Full-CNN Adam fine-tuning with feature-collision poisons.
3. Frozen-feature Adam using the same clean checkpoint, targets, bases and
   poison tensors.
4. Frozen-feature L-BFGS using the same frozen-feature experiment.

## Setup

From the directory containing the clone, enter the repository and install its
dependencies:

```bash
cd cs228-assignment2
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Run the experiment commands below from the repository root.

Implementation modules and command-line entry points are in `src/`; tests are
in `test/`.

The first experiment downloads CIFAR-10 into `data/cifar10/` if it is not
already present. Dataset files, model checkpoints, logs, generated figures and
experiment output directories are ignored by Git.

## Run all experiments through 100 epochs

Use fresh output directory names for each run. The commands below reproduce the
full 100-epoch pipeline and preserve the checkpoint handoff between experiments.

### 1. Clean baseline

This trains and evaluates the clean model without generating poisons:

```bash
python3 src/experiment_cli.py \
  --epochs 100 \
  --baseline-only \
  --output-dir outputs_baseline_100ep
```

The important artifact is `outputs_baseline_100ep/clean_model.pt`.

### 2. Main full-CNN Adam experiment

This uses the clean checkpoint, creates one poison per target, retrains the
full CNN with Adam, and writes the main experiment figures and metrics:

```bash
python3 src/experiment_cli.py \
  --epochs 100 \
  --clean-checkpoint outputs_baseline_100ep/clean_model.pt \
  --output-dir outputs_main_100ep
```

### 3. Frozen-feature Adam comparison

This runs both full-CNN Adam and frozen-feature Adam on the same poison setup.
Both modes train for the fixed `--retrain-epochs` budget, unlike step 2, which
fine-tunes for the epoch count selected by the control's validation accuracy.
The generated reports show this in a "Retrain epochs" column. The default
checkpoint schedule evaluates epochs 10, 25, 50, 75 and 100:

```bash
python3 src/frozen_feature_experiment.py \
  --clean-checkpoint outputs_main_100ep/clean_model.pt \
  --retrain-epochs 100 \
  --checkpoint-epochs 10 25 50 75 100 \
  --output-dir outputs_comparison_100ep
```

### 4. Frozen-feature L-BFGS comparison

This reuses the frozen-feature Adam run's clean checkpoint, targets, bases and
poisons, and fits new clean, control and poisoned linear heads from zero with
full-batch L-BFGS on the frozen CNN features. Its "clean" results come from
the refit clean head rather than the clean CNN, so a target the CNN classifies
correctly can be ineligible here:

```bash
python3 src/lbfgs_feature_experiment.py \
  --source-experiment outputs_comparison_100ep \
  --output-dir outputs_lbfgs_100ep_comparison \
  --max-iter 500
```

The L-BFGS `--max-iter` value is an optimizer iteration budget, not an epoch
count. Its source experiment still uses the 100-epoch Adam schedule above.
CIFAR-10 is read from `data/cifar10/` by default; pass `--data-dir` to use
another location. L-BFGS writes its own `attack_metrics.csv`,
`test_accuracy.csv` and `comparison.csv` rather than a `report/` directory.

## Outputs

Each poison-producing experiment writes the common required output set,
including:

- Individual poison visuals: `poison_1.png` through `poison_10.png`.
- Combined poison visuals: `final_poisons.png`, `poison_evolution.png` and
  `targets_bases_poisons.png`.
- `feature_distance.png`.
- `accuracy_before_after.png`.
- `clean_learning_curves.png` when clean training history is available.
- `metrics.json`, `target_results.csv` and experiment summaries.
- `run.log`.

The baseline-only run intentionally produces clean-model artifacts and no
poison visuals.

The default control fine-tuning budget is 20 epochs. The frozen-feature Adam
comparison uses only retraining seed 42 by default; pass `--seeds` explicitly
to run additional seeds.

## Logging

Training epoch status messages are printed and written to `run.log` every 20
epochs, with the final epoch also reported when it is not a multiple of 20.
Batch progress and poison-iteration logging remain controlled by the relevant
CLI options.

## Tests

Run the test suite with:

```bash
PYTHONPATH=src python3 -m unittest discover -s test -q
```

No datasets or generated experiment outputs should be staged or committed.
