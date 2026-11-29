"""Clean-label feature-collision poisoning on a small CIFAR-10 subset."""
from __future__ import annotations

# Direct invocation uses the same early logging as feature_collision.py.
if __name__ == "__main__":
    from experiment_cli import main
    main()
    raise SystemExit

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

from experiment_cli import LOGGER, configure_logging, parse_args
import console_summary as console

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10

from experiment_visuals import (write_accuracy_figure, write_poison_figures,
                                write_target_comparison_figure)
from experiment_protocol import (DEFAULT_SHOW_AT, build_target_results, pixel_penalty_coefficient,
                                 plan_training_split, select_target_indices, snapshot_iterations,
                                 target_counts, validate_args)

CIFAR_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
PROTOCOL_VERSION = 5


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def images_from_dataset(dataset: CIFAR10, indices: list[int]) -> torch.Tensor:
    return torch.from_numpy(dataset.data[indices].copy()).permute(0, 3, 1, 2).float() / 255.0


class SmallCIFARNet(nn.Module):
    """Three convolution blocks and a 128-dimensional penultimate feature."""
    def __init__(self, num_classes: int, feature_dim: int = 128,
                 embedding_activation: str = "leaky_relu"):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2))
        activation = {"leaky_relu": lambda: nn.LeakyReLU(0.1), "relu": nn.ReLU,
                      "linear": nn.Identity}[embedding_activation]()
        self.embedding = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, feature_dim), activation)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        feature = self.embedding(self.features(x))
        return self.classifier(feature), feature


def state_dict_digest(state: dict) -> str:
    """Hash tensor contents rather than serialization metadata."""
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}:".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def train_model(images: torch.Tensor, labels: torch.Tensor, num_classes: int, epochs: int,
                batch_size: int, lr: float, device: torch.device, seed: int,
                stage: str = "Training", log_every: int = 50,
                validation: tuple[torch.Tensor, torch.Tensor] | None = None,
                embedding_activation: str = "leaky_relu",
                initial_state: dict | None = None,
                freeze_extractor: bool = False,
                checkpoint_epochs: set[int] | None = None) -> SmallCIFARNet:
    started = perf_counter()
    LOGGER.info("%s: starting %d epochs, %d images, batch size %d, seed %d",
                stage, epochs, len(images), batch_size, seed)
    if epochs < 0 or (epochs == 0 and initial_state is None):
        raise ValueError("Zero training epochs require an initial model state.")
    if freeze_extractor and initial_state is None:
        raise ValueError("Freezing the extractor requires a clean checkpoint.")
    seed_everything(seed)
    model = SmallCIFARNet(num_classes, embedding_activation=embedding_activation).to(device)
    if initial_state is not None:
        # load_state_dict copies tensors, including BatchNorm buffers, rather
        # than sharing their storage with the clean model or the other run.
        model.load_state_dict(initial_state)
    initial_digest = state_dict_digest(model.state_dict())
    if freeze_extractor:
        for module in (model.features, model.embedding):
            module.requires_grad_(False)
    # Separate the shuffle RNG from model operations so matched runs visit the
    # same sample positions even if training later gains stochastic layers.
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(images, labels), batch_size=batch_size,
                        shuffle=True, generator=generator)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=lr, weight_decay=1e-4)
    history, best_state, best_key, selected_epoch = [], None, None, epochs
    checkpoint_epochs = set(checkpoint_epochs or ())
    if any(epoch < 1 or epoch > epochs for epoch in checkpoint_epochs):
        raise ValueError("Checkpoint epochs must be between 1 and the training budget.")
    checkpoints = {}
    if initial_state is not None and validation is not None:
        val_loss, val_accuracy = validation_metrics(model, *validation, batch_size, device)
        history.append({"epoch": 0, "train_loss": None, "train_accuracy": None,
                        "validation_loss": val_loss, "validation_accuracy": val_accuracy})
        best_key, selected_epoch = (val_accuracy, -val_loss), 0
        best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        LOGGER.info("%s: initial validation accuracy %.1f%%, loss %.4f", stage, 100 * val_accuracy, val_loss)
    for epoch in range(1, epochs + 1):
        epoch_started = perf_counter()
        report_epoch = epoch % 20 == 0 or epoch == epochs
        loss_sum, correct, seen = 0.0, 0, 0
        model.train()
        if freeze_extractor:
            # Frozen BatchNorm running statistics are part of the feature map.
            # requires_grad_(False) alone would still let these buffers change.
            model.features.eval()
            model.embedding.eval()
        for batch, (x, y) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            x, y = x.to(device), y.to(device)
            logits, _ = model(x); loss = F.cross_entropy(logits, y)
            loss.backward(); optimizer.step()
            loss_sum += loss.detach().item() * len(y)
            correct += (logits.detach().argmax(1) == y).sum().item()
            seen += len(y)
            if report_epoch and (batch == 1 or batch % log_every == 0 or batch == len(loader)):
                LOGGER.info("%s: epoch %d/%d, batch %d/%d, loss %.4f, accuracy %.1f%%",
                            stage, epoch, epochs, batch, len(loader), loss_sum / seen, 100 * correct / seen)
        record = {"epoch": epoch, "train_loss": loss_sum / seen, "train_accuracy": correct / seen}
        if validation is not None:
            val_loss, val_accuracy = validation_metrics(model, *validation, batch_size, device)
            record.update(validation_loss=val_loss, validation_accuracy=val_accuracy)
            # Accuracy is primary; cross-entropy breaks ties. Targets and test
            # data never participate in checkpoint selection.
            key = (val_accuracy, -val_loss)
            if best_key is None or key > best_key:
                best_key, selected_epoch = key, epoch
                best_state = {name: value.detach().cpu().clone()
                              for name, value in model.state_dict().items()}
            if report_epoch:
                LOGGER.info("%s: validation accuracy %.1f%%, loss %.4f; best epoch %d",
                            stage, 100 * val_accuracy, val_loss, selected_epoch)
        history.append(record)
        if epoch in checkpoint_epochs:
            checkpoints[epoch] = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        if report_epoch:
            elapsed = perf_counter() - started
            LOGGER.info("%s: epoch %d/%d complete in %.1fs; elapsed %.1fs, ETA %.1fs",
                        stage, epoch, epochs, perf_counter() - epoch_started,
                        elapsed, elapsed / epoch * (epochs - epoch))
    if best_state is not None:
        model.load_state_dict(best_state)
        LOGGER.info("%s: restored validation-selected epoch %d/%d", stage, selected_epoch, epochs)
    model.training_history = history
    model.training_checkpoints = checkpoints
    model.training_summary = {
        "epochs_trained": epochs, "selected_epoch": selected_epoch,
        "selection": "validation accuracy, then lowest validation loss" if validation is not None else "final epoch",
        "initialization": "clean_checkpoint" if initial_state is not None else "random",
        "initial_state_sha256": initial_digest, "learning_rate": lr,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "freeze_extractor": freeze_extractor,
    }
    return model


@torch.no_grad()
def validation_metrics(model: SmallCIFARNet, images: torch.Tensor, labels: torch.Tensor,
                       batch_size: int, device: torch.device) -> tuple[float, float]:
    model.eval()
    loss_sum, correct = 0.0, 0
    loader = DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=False,
                        generator=torch.Generator().manual_seed(0))
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
    return loss_sum / len(labels), correct / len(labels)


@torch.no_grad()
def predict(model: SmallCIFARNet, images: torch.Tensor, batch_size: int,
            device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval(); loader = DataLoader(TensorDataset(images), batch_size=batch_size, shuffle=False)
    preds, probs = [], []
    for (x,) in loader:
        logits, _ = model(x.to(device)); probs.append(logits.softmax(1).cpu()); preds.append(logits.argmax(1).cpu())
    return torch.cat(preds).numpy(), torch.cat(probs).numpy()


def accuracy_report(predictions: np.ndarray, labels: np.ndarray, class_names: list[str]) -> dict:
    result = {name: float(np.mean(predictions[labels == i] == i)) if np.any(labels == i) else None
              for i, name in enumerate(class_names)}
    result["overall"] = float(np.mean(predictions == labels)); return result


def choose_subset(dataset: CIFAR10, classes: list[int], per_class: int, val_per_class: int,
                  seed: int) -> tuple[list[int], dict[int, list[int]]]:
    rng = np.random.default_rng(seed); val_indices, by_class = [], {}
    targets = np.asarray(dataset.targets)
    for cls in classes:
        indices = np.flatnonzero(targets == cls); rng.shuffle(indices)
        chosen = indices[:per_class].tolist(); val_indices.extend(chosen[:val_per_class])
        by_class[cls] = chosen[val_per_class:]
    return val_indices, by_class


@torch.no_grad()
def feature_distance(model: SmallCIFARNet, x: torch.Tensor,
                     target_features: torch.Tensor) -> torch.Tensor:
    _, features = model(x)
    return ((features - target_features) ** 2).sum(1)


def feature_distance_gradient(model: SmallCIFARNet, x: torch.Tensor,
                              target_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.detach().clone().requires_grad_(True); _, features = model(x)
    distances = ((features - target_features) ** 2).sum(1)
    return distances.detach(), torch.autograd.grad(distances.sum(), x)[0].detach()


def make_poisons(model: SmallCIFARNet, bases: torch.Tensor, targets: torch.Tensor,
                 iterations: int, step_size: float, beta: float, snapshot_every: int | None,
                 device: torch.device, show_at=DEFAULT_SHOW_AT, log_every: int = 50
                 ) -> tuple[torch.Tensor, np.ndarray, dict[int, torch.Tensor]]:
    started = perf_counter()
    LOGGER.info("Poison optimization: starting %d iterations for %d poisons", iterations, len(bases))
    model.eval()
    with torch.no_grad(): _, target_features = model(targets.to(device))
    b, x = bases.to(device).clone(), bases.to(device).clone()
    # Match the working example: beta weights mean squared pixel change in
    # [0, 1], while the proximal update below uses a squared-sum coefficient.
    beta = pixel_penalty_coefficient(beta, b[0].numel())
    shown = snapshot_iterations(iterations, snapshot_every, show_at)
    lam = torch.full((len(b), 1, 1, 1), step_size, device=device)
    distances, snapshots = [], {0: x.detach().cpu().clone()}
    d = feature_distance(model, x, target_features)
    objective = d + beta * ((x - b) ** 2).flatten(1).sum(1); distances.append(d.cpu().numpy())
    LOGGER.info("Poison optimization: iteration 0/%d, mean squared feature distance %.6g",
                iterations, d.mean().item())
    for iteration in range(1, iterations + 1):
        d, grad = feature_distance_gradient(model, x, target_features)
        z = x - lam * grad; x_new = ((z + 2 * lam * beta * b) / (1 + 2 * lam * beta)).clamp(0, 1)
        d_new = feature_distance(model, x_new, target_features)
        objective_new = d_new + beta * ((x_new - b) ** 2).flatten(1).sum(1); accept = objective_new <= objective
        x = torch.where(accept[:, None, None, None], x_new, x)
        objective = torch.where(accept, objective_new, objective)
        lam = torch.where(accept[:, None, None, None], lam, lam * 0.5)
        distances.append(d_new.where(accept, d).cpu().numpy())
        if iteration in shown: snapshots[iteration] = x.detach().cpu().clone()
        if iteration == 1 or iteration % log_every == 0 or iteration == iterations:
            elapsed = perf_counter() - started
            LOGGER.info("Poison optimization: iteration %d/%d, mean squared feature distance %.6g, "
                        "mean objective %.6g, accepted %d/%d; elapsed %.1fs, ETA %.1fs",
                        iteration, iterations, distances[-1].mean(), objective.mean().item(),
                        accept.sum().item(), len(b), elapsed, elapsed / iteration * (iterations - iteration))
    LOGGER.info("Poison optimization complete in %.1fs", perf_counter() - started)
    return x.detach().cpu(), np.asarray(distances), snapshots


def load_clean_baseline(path: Path, args: argparse.Namespace, splits: dict,
                        device: torch.device) -> tuple[SmallCIFARNet, dict, dict]:
    """Load exact clean weights; reject incompatible settings or held-out data."""
    path = path.resolve()
    if path.parent == Path(args.output_dir).resolve():
        raise ValueError("Use a separate output directory to preserve the source clean checkpoint.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    summary = checkpoint["summary"]
    # ReLU and LeakyReLU have identical state_dict keys. Reject a silent
    # activation change when loading legacy checkpoints without metadata.
    source_activation = summary["settings"].get("embedding_activation", "relu")
    if source_activation != args.embedding_activation:
        raise ValueError(f"Clean checkpoint embedding activation is {source_activation!r}; "
                         "use that activation or train a new clean baseline.")
    for name in ("classes", "target_class", "base_class", "per_class", "val_per_class",
                 "target_attempts", "seed", "epochs", "batch_size", "lr"):
        if summary["settings"][name] != getattr(args, name):
            raise ValueError(f"Clean checkpoint setting {name!r} differs; use its original value.")
    for name in ("train", "validation", "target_candidates", "bases"):
        if summary["split_indices"][name] != splits[name]:
            raise ValueError(f"Clean checkpoint {name!r} indices do not match this dataset split.")
    targets = summary["split_indices"]["targets"]
    if len(targets) != 10 or len(set(targets)) != 10 or not set(targets) <= set(splits["target_candidates"]):
        raise ValueError("Clean checkpoint must contain ten distinct held-out target candidates.")
    history = checkpoint.get("training_history")
    if history is None:
        # Compatibility with the original baseline-only checkpoint format.
        history = json.loads((path.parent / "clean_training_history.json").read_text())
    best = max(history, key=lambda row: (row["validation_accuracy"], -row["validation_loss"]))
    if best["epoch"] != summary["clean_training"]["selected_epoch"]:
        raise ValueError("Clean checkpoint selection does not match its training history.")
    model = SmallCIFARNet(len(args.classes), embedding_activation=args.embedding_activation).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.training_summary = summary["clean_training"]
    model.training_history = history
    provenance = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    LOGGER.info("Loaded clean checkpoint %s; selected epoch %d; SHA-256 %s", path,
                model.training_summary["selected_epoch"], provenance["sha256"])
    return model, summary, provenance


def write_baseline_outputs(out: Path, model: SmallCIFARNet, summary: dict) -> None:
    """Preserve the exact selected weights, including BatchNorm buffers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": {name: value.detach().cpu().clone()
                                     for name, value in model.state_dict().items()},
                "summary": summary, "training_history": model.training_history}, out / "clean_model.pt")
    (out / "baseline_summary.json").write_text(json.dumps(summary, indent=2))
    (out / "clean_training_history.json").write_text(json.dumps(model.training_history, indent=2))
    epochs = [row["epoch"] for row in model.training_history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("accuracy", "loss")):
        for split in ("train", "validation"):
            ax.plot(epochs, [row[f"{split}_{metric}"] for row in model.training_history], label=split)
        ax.axvline(model.training_summary["selected_epoch"], color="gray", linestyle="--", label="selected epoch")
        ax.set_xlabel("epoch"); ax.set_ylabel(metric); ax.legend()
    axes[0].set_ylim(0, 1.05)
    fig.tight_layout(); fig.savefig(out / "clean_learning_curves.png", dpi=160); plt.close(fig)


def write_outputs(out: Path, targets: torch.Tensor, bases: torch.Tensor, poisons: torch.Tensor,
                  snapshots: dict[int, torch.Tensor], distances: np.ndarray,
                  clean_report: dict, control_report: dict, poisoned_report: dict,
                  clean_val_report: dict, control_val_report: dict, poisoned_val_report: dict,
                  rows: list[dict], base_class: int, class_names: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_poison_figures(out, poisons, bases, targets, snapshots, distances)
    write_target_comparison_figure(out, targets, bases, poisons)
    write_accuracy_figure(out, clean_report, control_report, poisoned_report, class_names)
    (out / "metrics.json").write_text(json.dumps({"protocol_version": PROTOCOL_VERSION, "clean_test": clean_report,
        "control_test": control_report, "poisoned_test": poisoned_report,
        "clean_validation": clean_val_report, "control_validation": control_val_report,
        "poisoned_validation": poisoned_val_report, **target_counts(rows),
        "base_class": class_names[base_class], "target_results": rows}, indent=2))
    with (out / "target_results.csv").open("w", newline="") as f: writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    validate_args(args)
    out = Path(args.output_dir)
    configure_logging(out)
    started = perf_counter()
    log_every = getattr(args, "log_every", 50)
    seed_everything(args.seed); device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    LOGGER.info("Starting CIFAR-10 feature collision on %s; settings: %s", device, vars(args))
    LOGGER.info("Loading CIFAR-10 from %s (downloading if needed)", args.data_dir)
    classes, class_names = args.classes, [CIFAR_NAMES[i] for i in args.classes]
    train_ds = CIFAR10(root=args.data_dir, train=True, download=True); test_ds = CIFAR10(root=args.data_dir, train=False, download=True)
    LOGGER.info("CIFAR-10 loaded: %d training and %d test images", len(train_ds), len(test_ds))
    val_indices, by_class = choose_subset(train_ds, classes, args.per_class, args.val_per_class, args.seed)
    train_indices, target_candidates, base_indices = plan_training_split(
        by_class, classes, args.target_class, args.base_class, args.target_attempts)
    label_map = {c: i for i, c in enumerate(classes)}; val_images = images_from_dataset(train_ds, val_indices); val_labels = np.asarray([label_map[train_ds.targets[i]] for i in val_indices], dtype=np.int64)
    test_indices = [i for i, y in enumerate(test_ds.targets) if y in classes]; test_images = images_from_dataset(test_ds, test_indices); test_labels = np.asarray([label_map[test_ds.targets[i]] for i in test_indices], dtype=np.int64)
    train_images = images_from_dataset(train_ds, train_indices)
    train_labels = torch.tensor([label_map[train_ds.targets[i]] for i in train_indices], dtype=torch.long)
    LOGGER.info("Split ready: %d training, %d validation, %d test, %d target candidates, %d bases",
                len(train_indices), len(val_indices), len(test_indices), len(target_candidates), len(base_indices))
    source_summary, source_checkpoint = None, None
    if getattr(args, "clean_checkpoint", None) is not None:
        clean_model, source_summary, source_checkpoint = load_clean_baseline(
            args.clean_checkpoint, args,
            {"train": train_indices, "validation": val_indices,
             "target_candidates": target_candidates, "bases": base_indices}, device)
    else:
        clean_model = train_model(train_images, train_labels, 4, args.epochs,
                                  args.batch_size, args.lr, device, args.seed, "Initial clean training", log_every,
                                  validation=(val_images, torch.from_numpy(val_labels)),
                                  embedding_activation=args.embedding_activation)
    LOGGER.info("Evaluating clean model and selecting ten initially correct targets")
    candidate_images = images_from_dataset(train_ds, target_candidates)
    candidate_pred, _ = predict(clean_model, candidate_images, args.batch_size, device)
    LOGGER.info("Target candidates correctly classified: %d/%d",
                np.count_nonzero(candidate_pred == label_map[args.target_class]), len(target_candidates))
    target_indices = (source_summary["split_indices"]["targets"] if source_summary is not None
                      else select_target_indices(target_candidates, candidate_pred, label_map[args.target_class]))
    target_images = images_from_dataset(train_ds, target_indices)
    target_labels = np.full(10, label_map[args.target_class], dtype=np.int64)
    clean_target_pred, clean_target_probs = predict(clean_model, target_images, args.batch_size, device)
    if not np.all(clean_target_pred == target_labels):
        raise RuntimeError("All ten held-out targets must be initially correct before poisoning.")
    clean_test_pred, _ = predict(clean_model, test_images, args.batch_size, device); clean_report = accuracy_report(clean_test_pred, test_labels, class_names)
    clean_val_pred, _ = predict(clean_model, val_images, args.batch_size, device); clean_val_report = accuracy_report(clean_val_pred, val_labels, class_names)
    LOGGER.info("Clean evaluation: test accuracy %.1f%%, validation accuracy %.1f%%",
                100 * clean_report["overall"], 100 * clean_val_report["overall"])
    console.clean_summary(
        training_count=len(train_indices), test_predictions=clean_test_pred, test_labels=test_labels,
        target_indices=target_indices, target_labels=target_labels, target_predictions=clean_target_pred,
        target_probabilities=clean_target_probs, class_names=class_names)
    splits = {"train": train_indices, "validation": val_indices,
              "target_candidates": target_candidates, "targets": target_indices, "bases": base_indices}
    baseline_summary = {
        "protocol_version": PROTOCOL_VERSION, "run_type": "clean_baseline", "device": str(device),
        "embedding_activation": args.embedding_activation,
        "classes": class_names, "settings": {key: str(value) if isinstance(value, Path) else value
                                               for key, value in vars(args).items()}, "split_indices": splits,
        "source_clean_checkpoint": source_checkpoint,
        "initial_train_size": len(train_indices),
        "train_class_counts": {name: int((train_labels == i).sum()) for i, name in enumerate(class_names)},
        "clean_training": clean_model.training_summary,
        "clean_validation": clean_val_report, "clean_test": clean_report,
        "correct_target_candidates": int(np.count_nonzero(candidate_pred == label_map[args.target_class])),
        "clean_correct_targets": int(np.count_nonzero(clean_target_pred == target_labels)),
        "target_results": [{"dataset_index": int(index), "true_class": class_names[int(label)],
                            "clean_prediction": class_names[int(prediction)]}
                           for index, label, prediction in zip(target_indices, target_labels, clean_target_pred)],
    }
    write_baseline_outputs(out, clean_model, baseline_summary)
    if getattr(args, "baseline_only", False):
        LOGGER.info("Baseline complete in %.1fs; outputs: %s", perf_counter() - started, out.resolve())
        console.output_location(out, baseline_only=True)
        return
    base_images = images_from_dataset(train_ds, base_indices); base_label = label_map[args.base_class]
    poisons, distances, snapshots = make_poisons(
        clean_model, base_images, target_images, args.iterations, args.step_size,
        args.beta, args.snapshot_every, device, args.show_at, log_every)
    clean_poison_pred, _ = predict(clean_model, poisons, args.batch_size, device)
    console.poison_summary(
        bases=base_images, poisons=poisons, distances=distances, base_indices=base_indices,
        target_indices=target_indices, base_class=class_names[base_label],
        poison_predictions=clean_poison_pred, class_names=class_names)
    # Preserve the exact floating-point attack inputs and distance history;
    # exported PNGs are visualization artifacts and quantize pixel values.
    torch.save({"poisons": poisons, "bases": base_images, "targets": target_images,
                "distances": torch.from_numpy(distances), "snapshots": snapshots,
                "split_indices": splits}, out / "attack_tensors.pt")
    # Paired experiments: identical labels, image positions, initialization,
    # shuffle order and hyperparameters. Only the final ten image values differ.
    # Matches frozen_feature_experiment.py's default --seeds so both full-CNN runs share batch order.
    retrain_seed = 42
    augmented_labels = torch.cat([train_labels, torch.full((10,), base_label, dtype=torch.long)])
    initial_state = {name: value.detach().cpu().clone() for name, value in clean_model.state_dict().items()}
    paired_initial_digest = state_dict_digest(initial_state)
    paired_lr = args.finetune_lr
    control_epochs = args.finetune_epochs
    console.section("Retraining")
    console.emit("10 poisons total: one per target; each paired model starts from the clean checkpoint.")
    control_model = train_model(torch.cat([train_images, base_images]), augmented_labels,
                                4, control_epochs, args.batch_size, paired_lr, device, retrain_seed,
                                "Matched control training", log_every,
                                validation=(val_images, torch.from_numpy(val_labels)),
                                embedding_activation=args.embedding_activation, initial_state=initial_state)
    # Select duration using only control validation, then fix the same duration
    # for the poisoned run. Never select on targets, test data, or poison success.
    retrain_epochs = control_model.training_summary["selected_epoch"]
    if retrain_epochs == 0:
        # Zero epochs would make the "poisoned" model the clean model, so the attack could not act.
        raise RuntimeError("Control validation selected epoch 0 (no fine-tuning improves on the clean model); "
                           "the poisoned model would never see the poisons. Adjust --finetune-lr or "
                           "--finetune-epochs and rerun.")
    LOGGER.info("Paired %s: shared duration %d epochs, learning rate %g, seed %d",
                args.retrain_mode, retrain_epochs, paired_lr, retrain_seed)
    LOGGER.info("Evaluating matched control model")
    control_test_pred, _ = predict(control_model, test_images, args.batch_size, device)
    control_target_pred, control_target_probs = predict(control_model, target_images, args.batch_size, device)
    control_val_pred, _ = predict(control_model, val_images, args.batch_size, device)
    control_report = accuracy_report(control_test_pred, test_labels, class_names)
    control_val_report = accuracy_report(control_val_pred, val_labels, class_names)
    LOGGER.info("Control evaluation: test accuracy %.1f%%, validation accuracy %.1f%%",
                100 * control_report["overall"], 100 * control_val_report["overall"])
    console.emit(f"Shared fine-tuning duration: {retrain_epochs} epochs at learning rate {paired_lr:g}.")
    console.model_summary(
        label=f"Matched control (full-CNN Adam, seed {retrain_seed}; 10 unmodified bases)",
        training_count=len(augmented_labels), test_predictions=control_test_pred,
        test_labels=test_labels, clean_test_predictions=clean_test_pred, target_indices=target_indices,
        target_labels=target_labels, target_predictions=control_target_pred,
        target_probabilities=control_target_probs, class_names=class_names)
    retrain_model = train_model(torch.cat([train_images, poisons]), augmented_labels,
                                4, retrain_epochs, args.batch_size, paired_lr, device, retrain_seed,
                                "Poisoned training", log_every,
                                embedding_activation=args.embedding_activation, initial_state=initial_state)
    for model in (control_model, retrain_model):
        if model.training_summary["initial_state_sha256"] != paired_initial_digest:
            raise RuntimeError("Paired fine-tuning did not start from identical clean weights.")
    if state_dict_digest(clean_model.state_dict()) != paired_initial_digest:
        raise RuntimeError("The original clean checkpoint was modified during fine-tuning.")
    (out / "paired_training_history.json").write_text(json.dumps({
        "control": control_model.training_history, "poisoned": retrain_model.training_history}, indent=2))
    LOGGER.info("Evaluating poisoned model")
    poisoned_test_pred, _ = predict(retrain_model, test_images, args.batch_size, device)
    poisoned_target_pred, poisoned_target_probs = predict(retrain_model, target_images, args.batch_size, device)
    poisoned_report = accuracy_report(poisoned_test_pred, test_labels, class_names); poisoned_val_pred, _ = predict(retrain_model, val_images, args.batch_size, device); poisoned_val_report = accuracy_report(poisoned_val_pred, val_labels, class_names); out = Path(args.output_dir)
    rows = build_target_results(target_indices, target_labels, clean_target_pred,
                                control_target_pred, poisoned_target_pred, base_label, class_names)
    console.model_summary(
        label=f"Poisoned full-CNN Adam (seed {retrain_seed}; 10 poisons, one per target)",
        training_count=len(augmented_labels), test_predictions=poisoned_test_pred,
        test_labels=test_labels, clean_test_predictions=clean_test_pred, target_indices=target_indices,
        target_labels=target_labels, target_predictions=poisoned_target_pred,
        target_probabilities=poisoned_target_probs, class_names=class_names,
        control_test_predictions=control_test_pred)
    console.attack_summary(rows)
    LOGGER.info("Poisoned evaluation: test accuracy %.1f%%, validation accuracy %.1f%%; target counts: %s",
                100 * poisoned_report["overall"], 100 * poisoned_val_report["overall"], target_counts(rows))
    LOGGER.info("Writing figures, poisons and metrics to %s", out.resolve())
    write_outputs(out, target_images, base_images, poisons, snapshots, distances, clean_report,
                  control_report, poisoned_report, clean_val_report, control_val_report,
                  poisoned_val_report, rows, base_label, class_names)
    summary = {"protocol_version": PROTOCOL_VERSION, "device": str(device), "classes": class_names,
        "embedding_activation": args.embedding_activation, "retrain_mode": args.retrain_mode,
        "target_class": class_names[label_map[args.target_class]], "base_class": class_names[base_label],
        **target_counts(rows), "clean_validation": clean_val_report,
        "control_validation": control_val_report, "poisoned_validation": poisoned_val_report,
        "clean_test": clean_report, "control_test": control_report, "poisoned_test": poisoned_report,
        "poisoned_minus_control_test": {name: poisoned_report[name] - control_report[name]
                                         for name in ["overall"] + class_names},
        "initial_train_size": len(train_indices), "retrain_size": len(augmented_labels),
        "retrain_seed": retrain_seed,
        "retrain_epochs": retrain_epochs, "clean_training": clean_model.training_summary,
        "retrain_learning_rate": paired_lr, "paired_initial_state_sha256": paired_initial_digest,
        "control_training": control_model.training_summary,
        "poisoned_training": retrain_model.training_summary,
        "source_clean_checkpoint": source_checkpoint,
        "pixel_penalty": "beta * mean((poison - base)**2), pixels in [0, 1]",
        "pixel_penalty_coefficient": pixel_penalty_coefficient(args.beta, base_images[0].numel()),
        "snapshot_iterations": sorted(snapshots),
        "split_indices": {"train": train_indices, "validation": val_indices,
                          "target_candidates": target_candidates, "targets": target_indices,
                          "bases": base_indices}, "settings": baseline_summary["settings"]}
    torch.save({"control_state_dict": {name: value.detach().cpu().clone()
                                       for name, value in control_model.state_dict().items()},
                "poisoned_state_dict": {name: value.detach().cpu().clone()
                                        for name, value in retrain_model.state_dict().items()},
                "summary": summary}, out / "retrained_models.pt")
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2))
    from report_results import write_run_report
    write_run_report(out)
    LOGGER.info("Run complete in %.1fs; outputs: %s", perf_counter() - started, out.resolve())
    console.output_location(out)


