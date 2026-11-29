"""Compare full-CNN fine-tuning with frozen-feature Adam on identical poisons.

Example (run from the repository root; see README.md for the full pipeline):
  python3 src/experiment_cli.py --epochs 100 --device cpu --baseline-only \\
    --output-dir outputs_baseline_100ep
  python3 src/experiment_cli.py --epochs 100 --device cpu \\
    --clean-checkpoint outputs_baseline_100ep/clean_model.pt \\
    --output-dir outputs_main_100ep
  python3 src/frozen_feature_experiment.py \\
    --clean-checkpoint outputs_main_100ep/clean_model.pt \\
    --output-dir outputs_comparison_100ep

--clean-checkpoint is required; use the clean_model.pt from your own run.
Unlike the main run, both feature modes train for a fixed --retrain-epochs
budget instead of a validation-selected duration.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from experiment_cli import LOGGER, configure_logging, load_module
import console_summary as console
from baseline_report_table import write_baseline_table
from experiment_report_table import write_experiment_tables
from experiment_visuals import (write_comparison_accuracy_figure, write_learning_curves,
                                 write_poison_figures, write_target_comparison_figure)

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clean-checkpoint", type=Path, required=True,
                        help="Clean checkpoint produced by your main experiment or baseline-only run.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "cifar10")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42],
                        help="Retraining seed(s) (default: 42).")
    parser.add_argument("--retrain-epochs", type=int, default=100,
                        help="Fixed Adam epochs for both feature modes and their controls (default: 100).")
    parser.add_argument("--checkpoint-epochs", type=int, nargs="+", default=[10, 25, 50, 75, 100],
                        help="Epochs at which to save/evaluate paired models (default: 10 25 50 75 100).")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--step-size", type=float, default=.08)
    parser.add_argument("--beta", type=float, default=10.)
    args = parser.parse_args()
    import math
    if args.retrain_epochs < 1 or args.iterations < 1:
        parser.error("Epochs and iterations must be positive.")
    if (not args.checkpoint_epochs or len(set(args.checkpoint_epochs)) != len(args.checkpoint_epochs)
            or any(epoch < 1 or epoch > args.retrain_epochs for epoch in args.checkpoint_epochs)):
        parser.error("Checkpoint epochs must be distinct and within --retrain-epochs.")
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        parser.error("Seeds must be distinct nonnegative integers.")
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.step_size)):
        parser.error("Learning rate and step size must be finite and positive.")
    if not math.isfinite(args.beta) or args.beta < 0:
        parser.error("Beta must be finite and nonnegative.")
    if args.output_dir is None:
        args.output_dir = PROJECT_ROOT / ("outputs_frozen_adam_1pp_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    return args


def select_bases(dataset_labels, splits, base_class):
    """Reuse exactly the ten held-out bases, one for each saved target."""
    bases = list(splits["bases"])
    if len(bases) != 10 or len(set(bases)) != 10:
        raise ValueError("Need exactly ten distinct held-out bases.")
    if any(dataset_labels[i] != base_class for i in bases):
        raise ValueError("Original bases must have the base-class label.")
    for name in ("train", "validation", "target_candidates", "targets"):
        if set(bases) & set(splits[name]):
            raise ValueError(f"Base images overlap {name}.")
    return bases


def extractor_state(state):
    return {name: value for name, value in state.items()
            if name.startswith(("features.", "embedding."))}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collision_metrics(model, poisons, targets, reference_features, exp):
    import torch

    model.eval()
    with torch.no_grad():
        _, poison_features = model(poisons)
        _, target_features = model(targets)
    squared = ((poison_features - target_features) ** 2).sum(1)
    return {
        "mean_squared_feature_distance": squared.mean().item(),
        "squared_feature_distances": squared.tolist(),
        "mean_target_feature_drift_squared": ((target_features - reference_features) ** 2).sum(1).mean().item(),
        "extractor_sha256": exp.state_dict_digest(extractor_state(model.state_dict())),
    }


def make_figures(out, aggregated):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = [f"{row['feature_mode']}\n{row['poisons_per_target']} per target" for row in aggregated]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4))
    for offset, key, label in ((-.18, "mean_successful_targets", "Targeted successes"),
                                (.18, "mean_controlled_successful_targets", "Controlled successes")):
        bars = ax.bar(x + offset, [row[key] for row in aggregated], .36, label=label)
        ax.bar_label(bars, fmt="%.2g", padding=3)
    ax.set_xticks(x, labels); ax.set_ylim(0, 10)
    ax.set_ylabel("Successful targets out of 10 (mean)")
    ax.set_title(f"Results across {len(aggregated[0]['successful_targets_by_seed'])} retraining seeds")
    ax.legend(); fig.tight_layout()
    fig.savefig(out / "success_comparison.png", dpi=160); plt.close(fig)


def write_accuracy_outputs(out, summary, target_rows):
    """Write mode-specific seed averages from either new or saved results."""
    feature_modes = {}
    for mode in ("trainable", "frozen"):
        group = [row for row in summary["conditions"] if row["feature_mode"] == mode]
        if not group or any(row["poisons_per_target"] != 1 for row in group):
            raise ValueError("Need one-poison results for both feature modes.")
        seeds = [row["seed"] for row in group]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Duplicate retraining seeds for {mode}.")
        reports = {
            f"{stage}_test": {
                key: mean(row[stage]["test"][key] for row in group)
                for key in ("overall", *summary["classes"])
            } for stage in ("control", "poisoned")
        }
        feature_modes[mode] = {"seeds": sorted(seeds), **reports}
    metrics = {
        "clean_test": summary["clean"]["test"],
        "aggregation": "Mean across retraining seeds within each feature mode.",
        "feature_modes": feature_modes, "target_results": target_rows, "poisons_per_target": 1,
    }
    write_comparison_accuracy_figure(out, metrics["clean_test"], feature_modes, summary["classes"])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def run(args):
    np = load_module("numpy")
    torch = load_module("torch")
    exp = load_module("cifar10_feature_collision")
    from experiment_protocol import build_target_results, target_counts

    started = perf_counter()
    device = torch.device("cpu")
    checkpoint = torch.load(args.clean_checkpoint, map_location="cpu", weights_only=True)
    saved = checkpoint["summary"]
    settings = argparse.Namespace(**saved["settings"])
    settings.output_dir = args.output_dir
    settings.embedding_activation = saved["settings"].get("embedding_activation", "relu")
    # Dataset integrity and the original deterministic split are checked before
    # loading the checkpoint, using the main experiment's compatibility checks.
    dataset = exp.CIFAR10(root=str(args.data_dir), train=True, download=False)
    test_dataset = exp.CIFAR10(root=str(args.data_dir), train=False, download=False)
    validation_indices, by_class = exp.choose_subset(
        dataset, settings.classes, settings.per_class, settings.val_per_class, settings.seed)
    from experiment_protocol import plan_training_split
    training_indices, candidates, original_bases = plan_training_split(
        by_class, settings.classes, settings.target_class, settings.base_class, settings.target_attempts)
    reconstructed = {"train": training_indices, "validation": validation_indices,
                     "target_candidates": candidates, "bases": original_bases}
    clean, saved, provenance = exp.load_clean_baseline(args.clean_checkpoint, settings, reconstructed, device)
    clean.eval()
    clean.requires_grad_(False)
    initial = {name: value.clone() for name, value in clean.state_dict().items()}
    initial_digest = exp.state_dict_digest(initial)
    extractor_digest = exp.state_dict_digest(extractor_state(initial))
    splits = saved["split_indices"]
    target_indices = splits["targets"]
    target_images = exp.images_from_dataset(dataset, target_indices)
    base_indices = select_bases(dataset.targets, splits, settings.base_class)
    base_images = exp.images_from_dataset(dataset, base_indices)
    label_map = {label: index for index, label in enumerate(settings.classes)}
    class_names = [exp.CIFAR_NAMES[label] for label in settings.classes]
    base_label, target_label = label_map[settings.base_class], label_map[settings.target_class]
    target_labels = np.full(10, target_label, dtype=np.int64)
    clean_predictions, clean_probabilities = exp.predict(clean, target_images, settings.batch_size, device)
    if not np.all(clean_predictions == target_labels):
        raise RuntimeError("All ten saved targets must be initially correct.")
    training_images = exp.images_from_dataset(dataset, training_indices)
    training_labels = torch.tensor([label_map[dataset.targets[i]] for i in training_indices])
    test_indices = [i for i, label in enumerate(test_dataset.targets) if label in settings.classes]
    test_images = exp.images_from_dataset(test_dataset, test_indices)
    test_labels = np.array([label_map[test_dataset.targets[i]] for i in test_indices])
    val_images = exp.images_from_dataset(dataset, validation_indices)
    val_labels = np.array([label_map[dataset.targets[i]] for i in validation_indices])

    def evaluation(model):
        test_predictions, _ = exp.predict(model, test_images, settings.batch_size, device)
        val_predictions, _ = exp.predict(model, val_images, settings.batch_size, device)
        return {"test": exp.accuracy_report(test_predictions, test_labels, class_names),
                "validation": exp.accuracy_report(val_predictions, val_labels, class_names)}, test_predictions

    clean_evaluation, clean_test_predictions = evaluation(clean)
    LOGGER.info("Same clean checkpoint and ten targets; clean test accuracy %.3f%%", 100 * clean_evaluation["test"]["overall"])
    console.clean_summary(
        training_count=len(training_indices), test_predictions=clean_test_predictions,
        test_labels=test_labels, target_indices=target_indices, target_labels=target_labels,
        target_predictions=clean_predictions, target_probabilities=clean_probabilities, class_names=class_names)
    LOGGER.info("Generating ten poisons: one per target, using the ten original bases")
    poisons, distances, snapshots = exp.make_poisons(
        clean, base_images, target_images, args.iterations, args.step_size,
        args.beta, None, device, log_every=100)
    clean_poison_predictions, _ = exp.predict(clean, poisons, settings.batch_size, device)
    console.poison_summary(
        bases=base_images, poisons=poisons, distances=distances, base_indices=base_indices,
        target_indices=target_indices, base_class=class_names[base_label],
        poison_predictions=clean_poison_predictions, class_names=class_names)
    with torch.no_grad():
        _, reference_features = clean(target_images)
    poison_mapping = [{"poison": i + 1, "target": i + 1,
                       "target_dataset_index": target_indices[i],
                       "base_dataset_index": base_indices[i], "slot": 1}
                      for i in range(10)]
    write_csv(args.output_dir / "poison_mapping.csv", poison_mapping)
    torch.save({"poisons": poisons, "bases": base_images, "targets": target_images,
                "distances": torch.from_numpy(distances), "mapping": poison_mapping,
                "snapshots": snapshots,
                "source_clean_checkpoint": provenance, "split_indices": splits},
               args.output_dir / "attack_tensors.pt")
    console.section("Retraining")
    console.emit(f"10 poisons total: one per target; {args.retrain_epochs} fixed epochs at learning rate {args.lr:g}.")
    results, all_rows, convergence_results, convergence_target_rows = [], [], [], []
    checkpoint_epochs = tuple(sorted(args.checkpoint_epochs))
    checkpoint_dir = args.output_dir / "convergence_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for frozen in (False, True):
        mode = "frozen" if frozen else "trainable"
        count = 1
        n = count * 10
        labels = torch.cat([training_labels, torch.full((n,), base_label, dtype=torch.long)])
        clean_collision = collision_metrics(clean, poisons[:n], target_images[:n], reference_features[:n], exp)
        for seed in args.seeds:
            name = f"{mode}_{count}pp_seed{seed}"
            LOGGER.info("Condition %s: %d training images, %d epochs at lr %g", name, len(labels), args.retrain_epochs, args.lr)
            models, evaluations, collisions, test_predictions = {}, {}, {}, {}
            for treatment, appended in (("control", base_images[:n]), ("poisoned", poisons[:n])):
                model = exp.train_model(
                    torch.cat([training_images, appended]), labels, len(class_names),
                    args.retrain_epochs, settings.batch_size, args.lr, device, seed,
                    stage=f"{name} {treatment}", embedding_activation=settings.embedding_activation,
                    initial_state=initial, freeze_extractor=frozen,
                    checkpoint_epochs=set(checkpoint_epochs))
                if model.training_summary["initial_state_sha256"] != initial_digest:
                    raise RuntimeError("A paired model did not start from the clean checkpoint.")
                models[treatment] = model
                evaluations[treatment], test_predictions[treatment] = evaluation(model)
                collisions[treatment] = collision_metrics(
                    model, poisons[:n], target_images[:n], reference_features[:n], exp)
                if frozen and collisions[treatment]["extractor_sha256"] != extractor_digest:
                    raise RuntimeError("Frozen extractor parameters or BatchNorm buffers changed.")
            control_pred, control_probs = exp.predict(models["control"], target_images, settings.batch_size, device)
            poisoned_pred, poisoned_probs = exp.predict(models["poisoned"], target_images, settings.batch_size, device)
            rows = build_target_results(target_indices, target_labels, clean_predictions,
                                        control_pred, poisoned_pred, base_label, class_names)
            mode_name = "frozen-feature Adam" if frozen else "full-CNN Adam"
            for treatment, predictions, probabilities in (("control", control_pred, control_probs),
                                                           ("poisoned", poisoned_pred, poisoned_probs)):
                additions = "10 unmodified bases" if treatment == "control" else "10 poisons, one per target"
                console.model_summary(
                    label=f"{treatment.capitalize()} {mode_name} (seed {seed}; {additions})",
                    training_count=len(labels), test_predictions=test_predictions[treatment],
                    test_labels=test_labels, clean_test_predictions=clean_test_predictions,
                    target_indices=target_indices, target_labels=target_labels,
                    target_predictions=predictions, target_probabilities=probabilities, class_names=class_names,
                    control_test_predictions=test_predictions["control"] if treatment == "poisoned" else None)
            console.attack_summary(rows)
            for index, row in enumerate(rows):
                row.update(feature_mode=mode, poisons_per_target=count, seed=seed,
                           poisoned_target_class_probability=float(poisoned_probs[index, target_label]),
                           poisoned_base_class_probability=float(poisoned_probs[index, base_label]))
            all_rows.extend(rows)
            result = {"feature_mode": mode, "poisons_per_target": count, "seed": seed,
                      **target_counts(rows), "clean_collision": clean_collision,
                      "control_collision": collisions["control"], "poisoned_collision": collisions["poisoned"],
                      "control": evaluations["control"], "poisoned": evaluations["poisoned"],
                      "training": {key: model.training_summary for key, model in models.items()}}
            results.append(result)
            torch.save({"control_state_dict": models["control"].state_dict(),
                        "poisoned_state_dict": models["poisoned"].state_dict(),
                        "result": result}, args.output_dir / f"{name}_models.pt")
            (args.output_dir / f"{name}_history.json").write_text(json.dumps(
                {key: model.training_history for key, model in models.items()}, indent=2))
            LOGGER.info("%s: targeted %d/10; controlled %d/%d; poisoned test %.3f%%; feature distance %.4g -> %.4g",
                        name, result["successful_targets"], result["controlled_successful_targets"],
                        result["control_correct_targets"], 100 * evaluations["poisoned"]["test"]["overall"],
                        clean_collision["mean_squared_feature_distance"], collisions["poisoned"]["mean_squared_feature_distance"])
            # Keep a usable audit trail even if a later condition is interrupted.
            write_csv(args.output_dir / "target_results.csv", all_rows)
            (args.output_dir / "condition_results.json").write_text(json.dumps(results, indent=2))

            # Evaluate the exact saved training states at each predeclared
            # checkpoint. The same checkpoint epoch is used for the matched
            # control and poisoned models; no ASR or test metric selects it.
            final_states = {treatment: {
                name_: value.detach().cpu().clone()
                for name_, value in models[treatment].state_dict().items()
            } for treatment in ("control", "poisoned")}
            for epoch in checkpoint_epochs:
                checkpoint_evaluations, checkpoint_predictions = {}, {}
                checkpoint_target_predictions = {}
                for treatment in ("control", "poisoned"):
                    models[treatment].load_state_dict(models[treatment].training_checkpoints[epoch])
                    checkpoint_evaluations[treatment], checkpoint_predictions[treatment] = evaluation(models[treatment])
                    checkpoint_target_predictions[treatment], _ = exp.predict(
                        models[treatment], target_images, settings.batch_size, device)
                checkpoint_rows = build_target_results(
                    target_indices, target_labels, clean_predictions,
                    checkpoint_target_predictions["control"],
                    checkpoint_target_predictions["poisoned"], base_label, class_names)
                checkpoint_counts = target_counts(checkpoint_rows)
                checkpoint_result = {
                    "feature_mode": mode, "poisons_per_target": count, "seed": seed,
                    "epoch": epoch, **checkpoint_counts,
                    "clean_test": clean_evaluation["test"],
                    "clean_validation": clean_evaluation["validation"],
                    "control_test": checkpoint_evaluations["control"]["test"],
                    "poisoned_test": checkpoint_evaluations["poisoned"]["test"],
                    "control_validation": checkpoint_evaluations["control"]["validation"],
                    "poisoned_validation": checkpoint_evaluations["poisoned"]["validation"],
                }
                checkpoint_rows = [dict(row, feature_mode=mode, poisons_per_target=count,
                                        seed=seed, epoch=epoch)
                                   for row in checkpoint_rows]
                checkpoint_path = checkpoint_dir / f"{name}_epoch{epoch}.pt"
                torch.save({"control_state_dict": {
                                key: value.detach().cpu().clone()
                                for key, value in models["control"].state_dict().items()},
                            "poisoned_state_dict": {
                                key: value.detach().cpu().clone()
                                for key, value in models["poisoned"].state_dict().items()},
                            "feature_mode": mode, "seed": seed, "epoch": epoch,
                            "result": checkpoint_result}, checkpoint_path)
                checkpoint_result["checkpoint"] = str(checkpoint_path)
                convergence_results.append(checkpoint_result)
                # Keep a separate row-level audit trail so the normal final
                # report continues to contain exactly ten targets per condition.
                convergence_target_rows.extend(checkpoint_rows)
            for treatment in ("control", "poisoned"):
                models[treatment].load_state_dict(final_states[treatment])
            write_csv(args.output_dir / "target_results.csv", all_rows)
            (args.output_dir / "convergence_results.json").write_text(
                json.dumps(convergence_results, indent=2))
            write_csv(args.output_dir / "convergence_target_results.csv", convergence_target_rows)
    if exp.state_dict_digest(clean.state_dict()) != initial_digest:
        raise RuntimeError("Original clean checkpoint was modified.")
    aggregated = []
    for mode in ("trainable", "frozen"):
        count = 1
        group = [r for r in results if r["feature_mode"] == mode and r["poisons_per_target"] == count]
        aggregated.append({"feature_mode": mode, "poisons_per_target": count,
                           "successful_targets_by_seed": [r["successful_targets"] for r in group],
                           "controlled_successful_targets_by_seed": [r["controlled_successful_targets"] for r in group],
                           "mean_successful_targets": float(np.mean([r["successful_targets"] for r in group])),
                           "mean_controlled_successful_targets": float(np.mean([r["controlled_successful_targets"] for r in group])),
                           "mean_control_test_accuracy": float(np.mean([r["control"]["test"]["overall"] for r in group])),
                           "mean_poisoned_test_accuracy": float(np.mean([r["poisoned"]["test"]["overall"] for r in group])),
                           "mean_final_collision_distance": float(np.mean([r["poisoned_collision"]["mean_squared_feature_distance"] for r in group]))})
    summary = {"experiment": "Full-CNN versus frozen-feature Adam (one poison per target)", "poisons_per_target": 1, "device": "cpu",
               "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "epoch_policy": "Fixed budget with predeclared checkpoint epochs; no per-condition selection on targets, validation or test data.",
               "checkpoint_epochs": list(checkpoint_epochs),
               "source_clean_checkpoint": provenance, "initial_state_sha256": initial_digest,
               "initial_extractor_sha256": extractor_digest, "clean": clean_evaluation,
               "classes": class_names, "target_class": class_names[target_label], "base_class": class_names[base_label],
               "split_indices": splits, "initial_train_size": len(training_indices),
               "aggregated": aggregated, "conditions": results,
               "limitations": ["One clean-training seed, one target set and one poison bank; seeds vary retraining only.",
                               "Exactly ten poisons, one per target, with size-matched unmodified-base controls.",
                               "All conditions use Adam at the same fixed rate and duration; head-only optimization is not separately tuned.",
                               "Frozen-feature distance preservation is enforced; success still depends on target margins and classifier training."],
               "elapsed_seconds": perf_counter() - started}
    (args.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    write_csv(args.output_dir / "convergence_metrics.csv", [
        {"feature_mode": row["feature_mode"], "poisons_per_target": row["poisons_per_target"],
         "seed": row["seed"], "epoch": row["epoch"],
         "eligible_targets": row["clean_correct_targets"],
         "targeted_successes": row["successful_targets"],
         "targeted_asr": row["successful_targets"] / row["clean_correct_targets"]
         if row["clean_correct_targets"] else None,
         "control_correct_eligible_targets": row["control_correct_targets"],
         "controlled_successes": row["controlled_successful_targets"],
         "controlled_asr": row["controlled_successful_targets"] / row["clean_correct_targets"]
         if row["clean_correct_targets"] else None,
         "control_conditioned_asr": row["controlled_successful_targets"] / row["control_correct_targets"]
         if row["control_correct_targets"] else None}
        for row in convergence_results])
    write_csv(args.output_dir / "convergence_test_accuracy.csv", [
        {"feature_mode": row["feature_mode"], "poisons_per_target": row["poisons_per_target"],
         "seed": row["seed"], "epoch": row["epoch"], "stage": stage,
         "overall": row[f"{stage}_test"]["overall"],
         **{name: row[f"{stage}_test"][name] for name in class_names}}
        for row in convergence_results for stage in ("clean", "control", "poisoned")])
    write_csv(args.output_dir / "comparison.csv", aggregated)
    make_figures(args.output_dir, aggregated)
    # Keep the visual artifact set consistent with the main full-CNN run.
    title = "Full-CNN vs. Frozen-Feature Adam Comparison"
    write_poison_figures(args.output_dir, poisons, base_images, target_images, snapshots, distances, title)
    write_target_comparison_figure(args.output_dir, target_images, base_images, poisons, title)
    write_accuracy_outputs(args.output_dir, summary, all_rows)
    write_learning_curves(args.output_dir, checkpoint.get("training_history"),
                          checkpoint["summary"].get("clean_training", {}).get("selected_epoch"))
    write_baseline_table(args.output_dir, checkpoint["summary"])
    write_experiment_tables(args.output_dir, summary, all_rows)
    console.section("Adam comparison across retraining seeds")
    for row in aggregated:
        mode_name = "Frozen-feature Adam" if row["feature_mode"] == "frozen" else "Full-CNN Adam"
        console.emit(f"{mode_name}: mean targeted ASR {10 * row['mean_successful_targets']:.1f}%; "
                     f"mean controlled successes {row['mean_controlled_successful_targets']:.2f} of 10; "
                     f"mean test accuracy {100 * row['mean_poisoned_test_accuracy']:.2f}%.")
    from report_results import write_run_report
    write_run_report(args.output_dir)
    LOGGER.info("Adam comparison complete in %.1fs; outputs: %s", perf_counter() - started, args.output_dir.resolve())
    console.output_location(args.output_dir)


if __name__ == "__main__":
    args = parse_args()
    # Fail on existing outputs rather than overwriting a previous experiment.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    configure_logging(args.output_dir)
    try:
        run(args)
    except Exception:
        LOGGER.exception("Adam comparison failed")
        raise
