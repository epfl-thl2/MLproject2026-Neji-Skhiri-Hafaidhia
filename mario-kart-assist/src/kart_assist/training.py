from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from kart_assist.config import TrainingConfig
from kart_assist.evaluation import evaluate, majority_metrics, write_report
from kart_assist.dataset import SteeringDataset
from kart_assist.labels import CLASSES
from kart_assist.manifest import load_samples, split_by_session, summarize
from kart_assist.model import SteeringCNN, resolve_device
from kart_assist.preprocessing import FramePreprocessor


def train(source: Path, output: Path, config: TrainingConfig) -> dict:
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    samples = load_samples(source)
    training, validation = split_by_session(samples, config.validation_fraction, config.seed)
    counts = Counter(sample.steering for sample in training)
    missing = [label.value for label in CLASSES if not counts[label]]
    if missing:
        raise ValueError(f"Training split has no examples for: {', '.join(missing)}")

    baseline = majority_metrics(training, validation)
    training_sessions = sorted({sample.session_id for sample in training})
    validation_sessions = sorted({sample.session_id for sample in validation})

    preprocess = FramePreprocessor(config.image_width, config.image_height)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        SteeringDataset(training, preprocess), batch_size=config.batch_size,
        shuffle=True, generator=generator,
    )
    validation_loader = DataLoader(
        SteeringDataset(validation, preprocess), batch_size=config.batch_size,
    )

    model = SteeringCNN().to(device)
    weights = torch.tensor(
        [len(training) / (len(CLASSES) * counts[label]) for label in CLASSES],
        dtype=torch.float32, device=device,
    )
    loss_function = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    output.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_metrics = {}
    history = []
    print(f"Device: {device}; train: {summarize(training)}; validation: {summarize(validation)}")

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(images), targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(targets)

        metrics = evaluate(model, validation_loader, device)
        metrics.update(epoch=epoch, train_loss=total_loss / len(training))
        history.append(metrics)
        print(f"Epoch {epoch}: loss={metrics['train_loss']:.4f}, "
              f"val_acc={metrics['accuracy']:.4f}, val_F1={metrics['macro_f1']:.4f}")

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_metrics = metrics.copy()
            checkpoint = {
                "format_version": 1,
                "training_sessions": training_sessions,
                "validation_sessions": validation_sessions,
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

    report = {
        "config": asdict(config),
        "training": summarize(training),
        "validation": summarize(validation),
        "training_sessions": training_sessions,
        "validation_sessions": validation_sessions,
        "best_validation": best_metrics,
        "majority_baseline": baseline,
        "history": history,
    }
    write_report(output.with_suffix(".metrics.json"), report)
    return report
