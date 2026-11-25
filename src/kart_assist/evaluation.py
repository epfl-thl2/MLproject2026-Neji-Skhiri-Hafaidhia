"""Consistent metrics and evaluation of complete, unseen recording sessions."""

from collections import Counter
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from kart_assist.dataset import SteeringDataset
from kart_assist.labels import CLASSES, CLASS_TO_INDEX
from kart_assist.manifest import load_samples, summarize


def classification_metrics(confusion: torch.Tensor) -> dict:
    confusion = torch.as_tensor(confusion, dtype=torch.long, device="cpu")
    if confusion.shape != (len(CLASSES), len(CLASSES)) or (confusion < 0).any():
        raise ValueError("Expected a nonnegative 3-by-3 confusion matrix.")
    total = int(confusion.sum())
    if not total:
        raise ValueError("Cannot evaluate an empty dataset.")
    precision, recall, f1, support = {}, {}, {}, {}
    for index, label in enumerate(CLASSES):
        tp = int(confusion[index, index])
        actual = int(confusion[index].sum())
        predicted = int(confusion[:, index].sum())
        name = label.value
        support[name] = actual
        precision[name] = tp / predicted if predicted else 0.0
        recall[name] = tp / actual if actual else 0.0
        f1[name] = 2 * tp / (actual + predicted) if actual + predicted else 0.0
    return {
        "accuracy": int(confusion.trace()) / total,
        "macro_f1": sum(f1.values()) / len(CLASSES),
        "per_class_precision": precision,
        "per_class_recall": recall,
        "per_class_f1": f1,
        "support": support,
        "classes": [label.value for label in CLASSES],
        "confusion_matrix": confusion.tolist(),
    }


def majority_metrics(training, validation) -> dict:
    counts = Counter(sample.steering for sample in training)
    majority = max(CLASSES, key=lambda label: counts[label])
    return constant_metrics(validation, majority)


def constant_metrics(samples, label) -> dict:
    confusion = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.long)
    for sample in samples:
        confusion[CLASS_TO_INDEX[sample.steering], CLASS_TO_INDEX[label]] += 1
    return {"predicted_class": label.value, **classification_metrics(confusion)}


def evaluate(model, loader, device) -> dict:
    model.eval()
    confusion = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.long)
    with torch.inference_mode():
        for images, targets in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu()
            confusion += torch.bincount(
                targets.cpu() * len(CLASSES) + predictions, minlength=len(CLASSES) ** 2
            ).reshape(len(CLASSES), len(CLASSES))
    return classification_metrics(confusion)


def evaluate_checkpoint(checkpoint: Path, source: Path, device: str = "auto",
                        batch_size: int = 64, allow_overlap: bool = False) -> dict:
    from kart_assist.inference import SteeringPredictor
    from kart_assist.labels import Steering

    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    predictor = SteeringPredictor(checkpoint, device)
    samples = load_samples(source)
    metadata = predictor.metadata
    known = set(metadata.get("training_sessions", [])) | set(metadata.get("validation_sessions", []))
    sessions = sorted({sample.session_id for sample in samples})
    overlap = sorted(known.intersection(sessions))
    provenance_known = "training_sessions" in metadata and "validation_sessions" in metadata
    if not allow_overlap and (overlap or not provenance_known):
        reason = f"Sessions already used for fitting or selection: {overlap}" if overlap else "Checkpoint lacks session provenance"
        raise ValueError(reason + ". Use --allow-overlap for a diagnostic evaluation only.")

    def score(subset):
        loader = DataLoader(SteeringDataset(subset, predictor.preprocess), batch_size=batch_size)
        return evaluate(predictor.model, loader, predictor.device)

    report = {
        "checkpoint": str(checkpoint),
        "data": summarize(samples),
        "sessions": sessions,
        "held_out": provenance_known and not overlap,
        "overlapping_sessions": overlap,
        "metrics": score(samples),
        "per_session": {session: score([s for s in samples if s.session_id == session]) for session in sessions},
    }
    majority = metadata.get("majority_class")
    report["majority_baseline"] = constant_metrics(samples, Steering(majority)) if majority else None
    return report


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
