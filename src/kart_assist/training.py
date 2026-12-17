"""Imitation training of the steering CNN, with session-based splits and leakage checks."""

from collections import Counter
import copy
import math
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from kart_assist.config import TrainingConfig
from kart_assist.evaluation import evaluate, majority_metrics, write_report
from kart_assist.dataset import SteeringDataset
from kart_assist.labels import CLASSES
from kart_assist.manifest import load_samples, shift_labels, split_by_session, summarize
from kart_assist.model import SteeringCNN, resolve_device
from kart_assist.preprocessing import FramePreprocessor
from kart_assist.splits import partition, read_splits


def load_initial_weights(init: Path, config: TrainingConfig, validation_sessions, test_sessions):
    """Load a previous checkpoint to start from, refusing any leakage.

    The previous model has already learned from its training sessions (and those
    of any model it started from), so none of them may be validation or test
    sessions now. Sessions it used for model selection may not be test sessions.
    """
    checkpoint = torch.load(init, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError(f"{init}: unsupported checkpoint format")
    if checkpoint.get("classes") != [label.value for label in CLASSES]:
        raise ValueError(f"{init}: class mapping does not match this project")
    if (checkpoint.get("image_width"), checkpoint.get("image_height")) != (config.image_width, config.image_height):
        raise ValueError(f"{init}: image size differs from the training configuration")
    if checkpoint.get("config", {}).get("frame_stack", 1) != config.frame_stack:
        raise ValueError(f"{init}: frame_stack differs from the training configuration")
    if "training_sessions" not in checkpoint or "validation_sessions" not in checkpoint:
        raise ValueError(f"{init}: checkpoint does not record its sessions, so leakage cannot be ruled out")

    fitted = set(checkpoint["training_sessions"]) | set(checkpoint.get("prior_training_sessions", []))
    selected = set(checkpoint["validation_sessions"]) | set(checkpoint.get("prior_validation_sessions", []))
    leaked = sorted(fitted & (set(validation_sessions) | set(test_sessions)))
    if leaked:
        raise ValueError(f"{init} was trained on sessions that are now validation or test: "
                         f"{', '.join(leaked)}. Train from scratch instead.")
    leaked = sorted(selected & set(test_sessions))
    if leaked:
        raise ValueError(f"{init} used test sessions for model selection: {', '.join(leaked)}. "
                         "Train from scratch instead.")
    return checkpoint["model_state_dict"], sorted(fitted), sorted(selected)


def class_weights(counts: Counter, total: int, mode: str) -> list[float]:
    """Loss weight per class. "inverse" balances classes fully, "sqrt" halfway."""
    inverse = [total / (len(CLASSES) * counts[label]) for label in CLASSES]
    if mode == "none":
        return [1.0] * len(CLASSES)
    if mode == "sqrt":
        return [math.sqrt(weight) for weight in inverse]
    return inverse


def train(source: Path, output: Path, config: TrainingConfig, init: Path | None = None) -> dict:
    """Train a steering CNN on the manifests under `source` and save the best epoch
    (by validation macro-F1) to `output`, with a .metrics.json report next to it."""
    if init is not None and Path(init).resolve() == Path(output).resolve():
        raise ValueError("--output must differ from --init, so the starting model is kept.")
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    samples = shift_labels(load_samples(source), config.label_shift)
    entries = None
    test = []
    if config.splits_file:
        entries = read_splits(Path(config.splits_file))
        training, validation, test = partition(samples, entries)
        if not training or not validation:
            raise ValueError("The splits file leaves no training or no validation sessions in this data.")
    else:
        training, validation = split_by_session(samples, config.validation_fraction, config.seed)
    counts = Counter(sample.steering for sample in training)
    missing = [label.value for label in CLASSES if not counts[label]]
    if missing:
        raise ValueError(f"Training split has no examples for: {', '.join(missing)}")

    baseline = majority_metrics(training, validation)
    training_sessions = sorted({sample.session_id for sample in training})
    validation_sessions = sorted({sample.session_id for sample in validation})
    test_sessions = sorted({sample.session_id for sample in test})

    preprocess = FramePreprocessor(config.image_width, config.image_height)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        SteeringDataset(training, preprocess, config.frame_stack), batch_size=config.batch_size,
        shuffle=True, generator=generator,
    )
    validation_loader = DataLoader(
        SteeringDataset(validation, preprocess, config.frame_stack), batch_size=config.batch_size,
    )

    if config.predict_hop and any(sample.hop is None for sample in training + validation):
        raise ValueError("predict_hop needs a pressed_buttons column in every manifest.")
    model = SteeringCNN(config.frame_stack, hop=config.predict_hop).to(device)
    prior_training, prior_validation = [], []
    if init is not None:
        state, prior_training, prior_validation = load_initial_weights(
            Path(init), config, validation_sessions, test_sessions)
        # A hop model may start from a steering-only model: only the new hop output starts fresh.
        state = {key: value for key, value in state.items()
                 if not key.startswith("hop_head.") or config.predict_hop}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or any(not key.startswith("hop_head.") for key in missing):
            raise ValueError(f"{init}: weights do not fit this model ({missing or unexpected})")
        print(f"Starting from {init}" + (" (new hop output starts untrained)" if missing else ""))
    loss_weights = class_weights(counts, len(training), config.class_weighting)
    weights = torch.tensor(loss_weights, dtype=torch.float32, device=device)
    loss_function = nn.CrossEntropyLoss(weight=weights)
    hop_loss_function = None
    if config.predict_hop:
        held = sum(1 for sample in training if sample.hop)
        if not 0 < held < len(training):
            raise ValueError("predict_hop needs training frames both with and without R held.")
        # Same "sqrt" balancing idea as for steering: rare hop frames count a bit more.
        hop_loss_function = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(math.sqrt((len(training) - held) / held), device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    output.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_metrics = {}
    best_state = None
    history = []
    print(f"Device: {device}; train: {summarize(training)}; validation: {summarize(validation)}")

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, targets, hops in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            steering, hop = model.forward_all(images)
            loss = loss_function(steering, targets)
            if hop_loss_function is not None:
                loss = loss + config.hop_loss_weight * hop_loss_function(hop, hops.to(device).float())
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(targets)

        metrics = evaluate(model, validation_loader, device)
        metrics.update(epoch=epoch, train_loss=total_loss / len(training))
        history.append(metrics)
        hop_note = f", hop_F1={metrics['hop']['f1']:.4f}" if "hop" in metrics else ""
        print(f"Epoch {epoch}: loss={metrics['train_loss']:.4f}, "
              f"val_acc={metrics['accuracy']:.4f}, val_F1={metrics['macro_f1']:.4f}{hop_note}")

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_metrics = metrics.copy()
            best_state = copy.deepcopy(model.state_dict())
            checkpoint = {
                "format_version": 1,
                "training_sessions": training_sessions,
                "validation_sessions": validation_sessions,
                "test_sessions": test_sessions,
                "initialized_from": str(init) if init is not None else None,
                "prior_training_sessions": prior_training,
                "prior_validation_sessions": prior_validation,
                "majority_class": baseline["predicted_class"],
                "config": asdict(config),
                "best_epoch": epoch,
                "model_state_dict": model.state_dict(),
                "classes": [label.value for label in CLASSES],
                "image_width": config.image_width,
                "image_height": config.image_height,
            }
            temporary = output.with_suffix(output.suffix + ".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(output)

    validation_by_style = {}
    if entries is not None and best_state is not None:
        model.load_state_dict(best_state)
        for style in sorted({entries[s.session_id].style for s in validation}):
            subset = [s for s in validation if entries[s.session_id].style == style]
            loader = DataLoader(SteeringDataset(subset, preprocess, config.frame_stack),
                                batch_size=config.batch_size)
            validation_by_style[style] = {"frames": len(subset), **evaluate(model, loader, device)}

    report = {
        "config": asdict(config),
        "training": summarize(training),
        "validation": summarize(validation),
        "training_sessions": training_sessions,
        "validation_sessions": validation_sessions,
        "test_sessions_excluded": test_sessions,
        "initialized_from": str(init) if init is not None else None,
        "class_weights": dict(zip([label.value for label in CLASSES], loss_weights)),
        "best_validation": best_metrics,
        "validation_by_style": validation_by_style,
        "majority_baseline": baseline,
        "history": history,
    }
    write_report(output.with_suffix(".metrics.json"), report)
    return report
