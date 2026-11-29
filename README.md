# CS228 Assignment 2 - Ethan Machado

This repository contains the CIFAR-10 clean-label feature-collision
experiments for CS228. The active experiments compare:

1. A clean baseline model.
2. Full-CNN Adam fine-tuning with feature-collision poisons.
3. Frozen-feature Adam using the same clean checkpoint, targets, bases and
   poison tensors.
4. Frozen-feature L-BFGS reusing the Adam comparison's saved poison bank.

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

## Run the experiment pipeline

Use fresh output directory names for each run. The commands below reproduce the
pipeline with a 100-epoch clean-training budget, a validation-selected main
fine-tuning duration within a 20-epoch control budget, and a fixed 100-epoch
Adam comparison. Clean training also restores its best validation checkpoint;
100 epochs is its training budget, not necessarily the selected epoch.
The commands use CPU throughout because both comparison scripts run on CPU.
This keeps poison generation on the same device across the main and Adam
comparison runs.

The default subset contains 500 images from each of airplane, automobile, cat
and dog. It reserves 50 validation images per class, 50 cat target candidates
and ten dog bases before clean training. Ten initially correct cats are kept
as targets; neither the candidate pool nor the bases enter clean training.
The CNN has three convolution blocks, a 128-dimensional penultimate feature
vector and a four-class linear output layer.

Poison generation defaults to 1,000 iterations with snapshots at iterations
0, 10, 50, 200 and 1,000. The assignment's iteration counts and snapshot
intervals are examples; use `--iterations` and `--show-at` or `--snapshot-every`
to change the main run's schedule. `--beta` weights mean squared pixel change,
so the proximal formula uses `beta / (3 * 32 * 32)` as its squared-sum
coefficient. Each poison starts at its base, takes a feature-distance gradient
step followed by the proximal update and clipping to [0, 1], and halves its
step size when a proposed update increases the combined objective.

### 1. Clean baseline

This trains and evaluates the clean model without generating poisons:

```bash
python3 src/experiment_cli.py \
  --epochs 100 \
  --device cpu \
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
  --device cpu \
  --clean-checkpoint outputs_baseline_100ep/clean_model.pt \
  --finetune-epochs 20 \
  --output-dir outputs_main_100ep
```

### 3. Frozen-feature Adam comparison

This runs both full-CNN Adam and frozen-feature Adam on the same poison setup.
It loads the clean checkpoint and regenerates poisons from the saved targets
and bases. With the same poison-generation settings and device, this reproduces
the main run's poisons and feature-distance history.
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
full-batch L-BFGS on the frozen CNN features. This is a supplemental comparison;
step 2 provides the assignment's full-CNN poisoning experiment. L-BFGS "clean"
results come from the refit clean head, so a target the clean CNN classifies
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
Before fitting, it verifies the recorded checkpoint SHA-256 and model state,
the poison bank's splits and target/base order, dataset images, mapping,
snapshots and feature distances. Mismatched source artifacts stop the run.

## Outputs

Each poisoning experiment, including L-BFGS with its reused poison bank, writes
the common output set:

- Individual poison visuals: `poison_1.png` through `poison_10.png`.
- Combined poison visuals: `final_poisons.png`, `poison_evolution.png` and
  `targets_bases_poisons.png`.
- `feature_distance.png`.
- `accuracy_before_after.png`. The Adam comparison has separate full-CNN and
  frozen-feature panels. Control and poisoned accuracy average retraining seeds
  within each feature mode; the initial clean CNN is shared.
- `clean_learning_curves.png` when clean training history is available.
- `baseline_accuracy_targets.png`: a 300-DPI requirement 3 table with overall
  and per-class validation/test accuracy, each selected target's index, true
  class and initial prediction, and confirmation that all ten are correct.
  Every run generates it automatically, including baseline-only runs. Comparison
  runs use the source clean CNN summary; the L-BFGS table describes that CNN
  before its linear head is refit.
- `metrics.json`, `target_results.csv` and experiment summaries. The Adam
  comparison's JSON stores `control_test`, `poisoned_test` and `seeds` under
  `feature_modes.trainable` and `feature_modes.frozen`, with shared `clean_test`
  at the top level. It does not combine accuracy across feature modes.
- Results tables: plain 300-DPI PNGs for requirements 5 and 6,
  generated automatically after retraining. Each table compares clean,
  matched-control and poisoned test accuracy overall and by class, includes
  changes in percentage points, and lists each target's predictions and attack
  outcome. It also reports targeted and controlled ASR with explicit denominators.
  Main Adam and L-BFGS write `experiment_results.png`. The Adam comparison
  writes a separate table per feature mode and seed as
  `experiment_results_trainable_seed42.png` or
  `experiment_results_frozen_seed42.png` (with the actual seed in each filename).
  L-BFGS uses its refit clean head for its before/after comparison and eligibility.
- `run.log`.

Two figures describe the shared clean baseline and poison-generation stage,
so their titles are fixed across experiments:

- `clean_learning_curves.png`: **Clean Baseline CNN (4-class CIFAR-10)**.
  These curves come from the clean checkpoint's training history. When
  validation history is available, the subtitle reports the best epoch,
  validation accuracy and validation loss; ties in accuracy use the lowest
  validation loss. These are clean CNN training curves even in the L-BFGS run,
  whose accuracy comparison uses a separately refit clean linear head.
- `feature_distance.png`: **Poison Generation: Clean Baseline Feature Distances**.
  Each line shows one poison's squared distance to its target in the fixed
  clean baseline's feature space over poison-optimization iterations. Matching
  poison-generation inputs produce matching curves, and L-BFGS plots the
  history saved by its source experiment. This figure does not track feature
  distances during subsequent CNN fine-tuning; those distances can change
  when the feature extractor is trained.

The combined poison images, poison-evolution figure, target/base/poison
comparison and accuracy comparison use the corresponding experiment's title.

The baseline-only run intentionally produces clean-model artifacts and no
poison visuals.

To regenerate just the baseline table from existing results without training:

```bash
python3 src/baseline_report_table.py \
  --summary outputs_main_100ep/baseline_summary.json
```

This writes `baseline_accuracy_targets.png` beside the summary. Use `--output`
to choose another PNG path. Metrics, targets and validation image counts come
from the run summary; no experiment results are hard-coded in the table.

To regenerate the experiment results tables from saved predictions and metrics:

```bash
python3 src/experiment_report_table.py \
  --run-dir outputs_main_100ep \
  --run-dir outputs_comparison_100ep \
  --run-dir outputs_lbfgs_100ep_comparison
```

Each table is saved in its experiment's output directory. Predictions stay
separate for each condition and seed. N/A identifies initially incorrect
targets excluded from attack-success rates. Use the existing
`poison_evolution.png` and `final_poisons.png` alongside these results tables
for the poison visualizations requested in requirement 6.

To combine Adam experiment results into CSVs and a Markdown summary without
retraining:

```bash
python3 src/report_results.py \
  --run-dir outputs_main_100ep \
  --run-dir outputs_comparison_100ep \
  --output-dir results_combined
```

Both CSVs retain the short `run` name and resolved `source_run_dir`. Runs with
the same folder name display their full paths in the summary. Accuracy averages
combine seeds only within the same source, method, retraining duration and
selection policy. Equivalent source paths passed more than once are read once.
Main and comparison Adam runs also write these exports automatically under
their own `report/` directories. This combiner accepts Adam runs; use the
L-BFGS run's own exports and `comparison.csv` for its optimizer comparison.

Targeted attack success means an initially correct target is predicted as the
base class after poisoning. Controlled success additionally requires the
matched unmodified-base control to retain the true-class prediction. Controlled
ASR uses the initially correct denominator; control-conditioned ASR uses the
subset also correct in the control. A zero denominator is reported as N/A.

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
