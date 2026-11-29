"""Face-style L-BFGS frozen-feature comparison for the active one-poison run.

This uses the same clean checkpoint, target set, bases and poison tensors as an
active frozen_feature_experiment.py run, but fits each linear head from zero
with float64 full-batch L-BFGS.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

import cifar10_feature_collision as exp
from experiment_cli import LOGGER, configure_logging
from baseline_report_table import write_baseline_table
from experiment_report_table import write_experiment_tables
from frozen_feature_experiment import select_bases
from experiment_protocol import build_target_results, target_counts
from experiment_visuals import (write_accuracy_figure, write_learning_curves,
                                 write_poison_figures, write_target_comparison_figure)

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-experiment", type=Path, required=True,
                   help="Active frozen_feature_experiment.py output directory.")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "cifar10")
    p.add_argument("--max-iter", type=int, default=500)
    p.add_argument("--weight-penalty", type=float, default=1e-4)
    args = p.parse_args()
    if args.max_iter < 1 or not math.isfinite(args.weight_penalty) or args.weight_penalty <= 0:
        p.error("--max-iter and --weight-penalty must be positive and finite.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    return args


def extract_features(model, images, batch_size):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(images[i:i + batch_size])[1].detach().cpu().double()
                          for i in range(0, len(images), batch_size)])


def fit_head(features, labels, num_classes, max_iter, weight_penalty, stage):
    x = features.double().cpu()
    y = labels.long().cpu()
    weight = torch.zeros(x.shape[1], num_classes, dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(num_classes, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weight, bias], lr=1.0, max_iter=max_iter,
        tolerance_grad=1e-10, tolerance_change=1e-14,
        history_size=50, line_search_fn="strong_wolfe")
    trace = []

    def closure():
        optimizer.zero_grad()
        ce = F.cross_entropy(x @ weight + bias, y)
        objective = ce + weight_penalty * weight.square().sum()
        objective.backward()
        trace.append({"closure": len(trace) + 1, "objective": objective.item(), "cross_entropy": ce.item()})
        return objective

    optimizer.step(closure)
    with torch.no_grad():
        ce = F.cross_entropy(x @ weight + bias, y)
        objective = ce + weight_penalty * weight.square().sum()
    diagnostics = {
        "optimizer": "L-BFGS", "dtype": "float64", "initialization": "zero weights and bias",
        "max_iter": max_iter, "weight_penalty": weight_penalty,
        "closure_evaluations": len(trace), "final_objective": objective.item(),
        "final_cross_entropy": ce.item(),
    }
    LOGGER.info("%s: %d closure evaluations, final objective %.6g",
                stage, len(trace), objective.item())
    return {"weight": weight.detach().cpu(), "bias": bias.detach().cpu()}, diagnostics, trace


def predict_head(head, features):
    with torch.no_grad():
        logits = features.double() @ head["weight"] + head["bias"]
        return logits.argmax(1).numpy(), logits.softmax(1).numpy()


def accuracy(model, images, labels, class_names):
    predictions, _ = predict_head(model, images)
    return exp.accuracy_report(predictions, labels.numpy(), class_names)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def load_source_checkpoint(source_summary):
    """Verify the exact checkpoint bytes and their identity in the source run."""
    provenance = source_summary["source_clean_checkpoint"]
    path = Path(provenance["path"]).resolve()
    contents = path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if digest != provenance.get("sha256"):
        raise ValueError("Source clean checkpoint SHA-256 does not match the recorded hash.")
    checkpoint = torch.load(io.BytesIO(contents), map_location="cpu", weights_only=True)
    if checkpoint["summary"]["split_indices"] != source_summary["split_indices"]:
        raise ValueError("Source splits, including target/base order, do not match the clean checkpoint.")
    if exp.state_dict_digest(checkpoint["model_state_dict"]) != source_summary["initial_state_sha256"]:
        raise ValueError("Source initial model state does not match the clean checkpoint.")
    return path, checkpoint, {"path": str(path), "sha256": digest}


def validate_poison_bank(bank, source_summary, dataset, settings):
    """Check bank identity, dataset image order and all displayed attack artifacts."""
    splits = source_summary["split_indices"]
    if bank.get("split_indices") != splits:
        raise ValueError("Poison bank splits or target/base order do not match the source experiment.")
    bank_provenance = bank.get("source_clean_checkpoint") or {}
    if bank_provenance.get("sha256") != source_summary["source_clean_checkpoint"]["sha256"]:
        raise ValueError("Poison bank clean checkpoint SHA-256 does not match the source experiment.")
    targets = splits["targets"]
    if (len(targets) != 10 or len(set(targets)) != 10
            or not set(targets) <= set(splits["target_candidates"])
            or any(set(targets) & set(splits[name]) for name in ("train", "validation"))
            or any(dataset.targets[i] != settings.target_class for i in targets)):
        raise ValueError("Need ten distinct held-out targets with the target-class label.")
    bases = select_bases(dataset.targets, splits, settings.base_class)
    expected_targets = exp.images_from_dataset(dataset, targets)
    expected_bases = exp.images_from_dataset(dataset, bases)

    def check_images(value, name):
        if (not isinstance(value, torch.Tensor) or value.shape != expected_bases.shape
                or value.dtype != expected_bases.dtype or not torch.isfinite(value).all()
                or (value < 0).any() or (value > 1).any()):
            raise ValueError(f"Poison bank {name} must contain ten finite float32 CIFAR-10 images in [0, 1].")

    for name in ("targets", "bases", "poisons"):
        check_images(bank.get(name), name)
    for name, expected in (("targets", expected_targets), ("bases", expected_bases)):
        if not torch.equal(bank[name], expected):
            raise ValueError(f"Poison bank {name} do not match the dataset images in source order.")
    expected_mapping = [
        {"poison": i + 1, "target": i + 1, "target_dataset_index": target,
         "base_dataset_index": base, "slot": 1}
        for i, (target, base) in enumerate(zip(targets, bases))
    ]
    if bank.get("mapping") != expected_mapping:
        raise ValueError("Poison bank mapping does not match the ordered source targets and bases.")
    iterations = source_summary["settings"]["iterations"]
    snapshots = bank.get("snapshots", {})
    if (0 not in snapshots or iterations not in snapshots
            or any(type(i) is not int or not 0 <= i <= iterations for i in snapshots)):
        raise ValueError("Poison bank snapshots must include the base and final iteration.")
    for iteration, images in snapshots.items():
        check_images(images, f"snapshot {iteration}")
    if not torch.equal(snapshots[0], bank["bases"]) or not torch.equal(snapshots[iterations], bank["poisons"]):
        raise ValueError("Poison bank initial/final snapshots do not match its bases/poisons.")
    distances = bank.get("distances")
    if (not isinstance(distances, torch.Tensor) or not distances.is_floating_point()
            or distances.shape != (iterations + 1, 10) or not torch.isfinite(distances).all()
            or (distances < 0).any()):
        raise ValueError("Poison bank distance history must have one finite nonnegative value per iteration and target.")
    for condition in source_summary["conditions"]:
        recorded = torch.tensor(condition["clean_collision"]["squared_feature_distances"], dtype=torch.float64)
        if recorded.shape != (10,) or not torch.allclose(distances[-1].double(), recorded, rtol=1e-4, atol=1e-6):
            raise ValueError("Poison bank final distances do not match the source experiment.")


def main():
    args = parse_args()
    configure_logging(args.output_dir)
    source = args.source_experiment
    source_summary = json.loads((source / "run_summary.json").read_text())
    checkpoint_path, checkpoint, provenance = load_source_checkpoint(source_summary)
    settings = argparse.Namespace(**checkpoint["summary"]["settings"])
    # Same legacy fallback as load_clean_baseline and frozen_feature_experiment.py.
    settings.embedding_activation = checkpoint["summary"]["settings"].get("embedding_activation", "relu")
    # Keep the checkpoint's training settings, but make the destination explicit
    # so the source checkpoint cannot be mistaken for this run's output.
    settings.output_dir = args.output_dir
    device = torch.device("cpu")
    dataset = exp.CIFAR10(root=str(args.data_dir), train=True, download=False)
    bank = torch.load(source / "attack_tensors.pt", map_location="cpu", weights_only=True)
    validate_poison_bank(bank, source_summary, dataset, settings)
    poisons = bank["poisons"]
    test_dataset = exp.CIFAR10(root=str(args.data_dir), train=False, download=False)
    splits = source_summary["split_indices"]
    train_images = exp.images_from_dataset(dataset, splits["train"])
    target_images = exp.images_from_dataset(dataset, splits["targets"])
    base_images = exp.images_from_dataset(dataset, splits["bases"])
    test_indices = [i for i, label in enumerate(test_dataset.targets) if label in settings.classes]
    test_images = exp.images_from_dataset(test_dataset, test_indices)
    label_map = {label: i for i, label in enumerate(settings.classes)}
    class_names = [exp.CIFAR_NAMES[label] for label in settings.classes]
    base_label, target_label = label_map[settings.base_class], label_map[settings.target_class]
    train_labels = torch.tensor([label_map[dataset.targets[i]] for i in splits["train"]])
    test_labels = torch.tensor([label_map[test_dataset.targets[i]] for i in test_indices])
    target_labels = torch.full((len(target_images),), target_label, dtype=torch.long)
    clean, _, loaded_provenance = exp.load_clean_baseline(checkpoint_path, settings, {
        "train": splits["train"], "validation": splits["validation"],
        "target_candidates": splits["target_candidates"], "bases": splits["bases"]}, device)
    if (loaded_provenance["sha256"] != provenance["sha256"]
            or exp.state_dict_digest(clean.state_dict()) != source_summary["initial_state_sha256"]):
        raise ValueError("Source clean checkpoint changed while loading.")
    clean.eval().requires_grad_(False)
    batch_size = settings.batch_size
    features = {
        "train": extract_features(clean, train_images, batch_size),
        "test": extract_features(clean, test_images, batch_size),
        "targets": extract_features(clean, target_images, batch_size),
        "bases": extract_features(clean, base_images, batch_size),
        "poisons": extract_features(clean, poisons, batch_size),
    }
    actual_distances = (features["poisons"] - features["targets"]).square().sum(1)
    if not torch.allclose(actual_distances, bank["distances"][-1].double(), rtol=1e-4, atol=1e-6):
        raise ValueError("Poison tensors do not match the saved target feature distances.")
    LOGGER.info("Validated source checkpoint SHA-256, poison bank identity and target feature distances")
    labels = torch.cat([train_labels, torch.full((len(base_images),), base_label, dtype=torch.long)])
    control_x = torch.cat([features["train"], features["bases"]])
    poisoned_x = torch.cat([features["train"], features["poisons"]])
    heads, diagnostics = {}, {}
    for name, x in (("clean", features["train"]), ("control", control_x), ("poisoned", poisoned_x)):
        y = train_labels if name == "clean" else labels
        heads[name], diagnostics[name], trace = fit_head(
            x, y, len(class_names), args.max_iter, args.weight_penalty, name)
        torch.save(heads[name], args.output_dir / f"{name}_head.pt")
        (args.output_dir / f"{name}_training.json").write_text(json.dumps(
            {"diagnostics": diagnostics[name], "closure_history": trace}, indent=2))

    clean_pred, _ = predict_head(heads["clean"], features["targets"])
    control_pred, _ = predict_head(heads["control"], features["targets"])
    poisoned_pred, poisoned_prob = predict_head(heads["poisoned"], features["targets"])
    rows = build_target_results(splits["targets"], target_labels.numpy(), clean_pred,
                                control_pred, poisoned_pred, base_label, class_names)
    counts = target_counts(rows)
    test_reports = {
        name: accuracy(heads[name], features["test"], test_labels, class_names)
        for name in ("clean", "control", "poisoned")}
    summary = {
        "experiment": "Face-style L-BFGS frozen-feature classifier",
        "source_experiment": str(source.resolve()), "source_clean_checkpoint": provenance,
        "optimizer": "L-BFGS", "features": "frozen CNN features", "poisons_per_target": 1,
        "classes": class_names, "target_class": class_names[target_label],
        "base_class": class_names[base_label], "split_indices": splits,
        "eligible_targets": counts["clean_correct_targets"],
        "eligibility_note": ("Targets were selected as correct by the clean CNN. Eligibility here uses the "
                             "refit clean L-BFGS head, which may misclassify some of them, so fewer than "
                             "ten targets can be eligible."),
        **counts, "test": test_reports, "training": diagnostics,
        "target_results": rows,
        "settings": {"max_iter": args.max_iter, "weight_penalty": args.weight_penalty,
                     "initialization": "zero weights and bias", "dtype": "float64",
                     "full_batch": True},
    }
    (args.output_dir / "target_results.json").write_text(json.dumps(rows, indent=2))
    write_csv(args.output_dir / "target_results.csv", rows)
    (args.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    write_csv(args.output_dir / "attack_metrics.csv", [{
        "method": "L-BFGS frozen features", "poisons_per_target": 1,
        "eligible_targets": counts["clean_correct_targets"],
        "targeted_successes": counts["successful_targets"],
        "targeted_asr": counts["successful_targets"] / counts["clean_correct_targets"]
        if counts["clean_correct_targets"] else None,
        "controlled_successes": counts["controlled_successful_targets"],
        "controlled_asr": counts["controlled_successful_targets"] / counts["clean_correct_targets"]
        if counts["clean_correct_targets"] else None,
    }])
    write_csv(args.output_dir / "test_accuracy.csv", [
        {"method": "L-BFGS frozen features", "stage": stage, **report}
        for stage, report in test_reports.items()])
    def adam_row(mode, method):
        # Read eligibility and successes from the source run's recorded conditions.
        group = [c for c in source_summary["conditions"] if c["feature_mode"] == mode]
        eligible = [c["clean_correct_targets"] for c in group]
        return {"method": method,
                "targeted_successes_mean": mean(c["successful_targets"] for c in group),
                "eligible_targets": mean(eligible),
                "targeted_asr_mean": mean(c["successful_targets"] / c["clean_correct_targets"]
                                          for c in group) if all(eligible) else None,
                "poisoned_test_accuracy_mean": mean(c["poisoned"]["test"]["overall"] for c in group)}

    write_csv(args.output_dir / "comparison.csv", [
        adam_row("trainable", "Adam full CNN (fixed epochs)"),
        adam_row("frozen", "Adam frozen features (fixed epochs)"),
        {"method": "L-BFGS frozen features", "targeted_successes_mean": counts["successful_targets"],
         "eligible_targets": counts["clean_correct_targets"],
         "targeted_asr_mean": counts["successful_targets"] / counts["clean_correct_targets"]
         if counts["clean_correct_targets"] else None,
         "poisoned_test_accuracy_mean": test_reports["poisoned"]["overall"]},
    ])
    # L-BFGS reuses the source poison bank, but now emits the same core visual
    # artifacts as the full-CNN Adam experiment for direct comparison.
    title = "Frozen-Feature L-BFGS Linear Head"
    write_poison_figures(args.output_dir, poisons, base_images, target_images,
                         bank["snapshots"], bank["distances"], title)
    write_target_comparison_figure(args.output_dir, target_images, base_images, poisons, title)
    write_accuracy_figure(args.output_dir, test_reports["clean"], test_reports["control"],
                          test_reports["poisoned"], class_names,
                          clean_label="clean L-BFGS head (refit, not the clean CNN)", title=title)
    write_learning_curves(args.output_dir, checkpoint.get("training_history"),
                          checkpoint["summary"].get("clean_training", {}).get("selected_epoch"))
    write_baseline_table(args.output_dir, checkpoint["summary"])
    write_experiment_tables(args.output_dir, summary, rows)
    (args.output_dir / "metrics.json").write_text(json.dumps({
        "clean_test": test_reports["clean"], "control_test": test_reports["control"],
        "poisoned_test": test_reports["poisoned"], "target_results": rows,
        "poisons_per_target": 1,
    }, indent=2))
    LOGGER.info("L-BFGS complete: targeted %d/%d; poisoned test accuracy %.3f%%; output %s",
                counts["successful_targets"], counts["clean_correct_targets"],
                100 * test_reports["poisoned"]["overall"], args.output_dir.resolve())


if __name__ == "__main__":
    main()
