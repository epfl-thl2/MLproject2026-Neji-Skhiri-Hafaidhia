"""Consistent metrics and evaluation of complete, unseen recording sessions."""

from collections import Counter
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from kart_assist.dataset import SteeringDataset
from kart_assist.labels import CLASSES, CLASS_TO_INDEX
from kart_assist.manifest import load_samples, shift_labels, summarize


def classification_metrics(confusion: torch.Tensor) -> dict:
    """Accuracy, macro-F1 and per-class precision, recall and F1 from a 3 x 3 confusion matrix (rows: true labels)."""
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
    """Validation metrics of always predicting the most common training class."""
    counts = Counter(sample.steering for sample in training)
    majority = max(CLASSES, key=lambda label: counts[label])
    return constant_metrics(validation, majority)


def constant_metrics(samples, label) -> dict:
    """Metrics of always predicting `label`."""
    confusion = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.long)
    for sample in samples:
        confusion[CLASS_TO_INDEX[sample.steering], CLASS_TO_INDEX[label]] += 1
    return {"predicted_class": label.value, **classification_metrics(confusion)}


def hop_metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    """Accuracy, precision, recall and F1 of the hop output from its confusion counts."""
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "share_held": (tp + fn) / total if total else 0.0,
        "frames": total,
    }


def evaluate(model, loader, device) -> dict:
    """Score a model on a data loader: steering metrics, plus hop metrics for hop models."""
    model.eval()
    confusion = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.long)
    hop_counts = [0, 0, 0, 0]   # tp, fp, fn, tn
    with torch.inference_mode():
        for images, targets, hops in loader:
            steering, hop = model.forward_all(images.to(device))
            predictions = steering.argmax(dim=1).cpu()
            confusion += torch.bincount(
                targets.cpu() * len(CLASSES) + predictions, minlength=len(CLASSES) ** 2
            ).reshape(len(CLASSES), len(CLASSES))
            if hop is not None:
                known = hops >= 0
                said, held = (hop.cpu() > 0)[known], (hops[known] > 0.5)
                hop_counts[0] += int((said & held).sum())
                hop_counts[1] += int((said & ~held).sum())
                hop_counts[2] += int((~said & held).sum())
                hop_counts[3] += int((~said & ~held).sum())
    metrics = classification_metrics(confusion)
    if getattr(model, "hop", False):
        metrics["hop"] = hop_metrics(*hop_counts)
    return metrics


def evaluate_checkpoint(checkpoint: Path, source: Path, device: str = "auto",
                        batch_size: int = 64, allow_overlap: bool = False,
                        split: str | None = None, splits_file: Path | None = None) -> dict:
    """Evaluate a saved checkpoint on recorded races, refusing races used for training or model selection unless allow_overlap is set."""
    from kart_assist.inference import SteeringPredictor
    from kart_assist.labels import Steering
    from kart_assist.splits import SPLITS, partition, read_splits

    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    predictor = SteeringPredictor(checkpoint, device)
    # Score against the same label definition the model was trained on.
    label_shift = predictor.metadata.get("config", {}).get("label_shift", 0)
    samples = shift_labels(load_samples(source), label_shift)
    entries = None
    if split is not None:
        if split not in SPLITS:
            raise ValueError(f"Split must be one of {', '.join(SPLITS)}")
        entries = read_splits(splits_file or Path("data/splits.csv"))
        samples = dict(zip(SPLITS, partition(samples, entries)))[split]
        if not samples:
            raise ValueError(f"No sessions in the '{split}' split are present in {source}")
    metadata = predictor.metadata
    known = (set(metadata.get("training_sessions", [])) | set(metadata.get("validation_sessions", []))
             | set(metadata.get("prior_training_sessions", [])) | set(metadata.get("prior_validation_sessions", [])))
    sessions = sorted({sample.session_id for sample in samples})
    overlap = sorted(known.intersection(sessions))
    provenance_known = "training_sessions" in metadata and "validation_sessions" in metadata
    if not allow_overlap and (overlap or not provenance_known):
        reason = f"Sessions already used for fitting or selection: {overlap}" if overlap else "Checkpoint lacks session provenance"
        raise ValueError(reason + ". Use --allow-overlap for a diagnostic evaluation only.")

    def score(subset):
        loader = DataLoader(SteeringDataset(subset, predictor.preprocess, predictor.frames),
                            batch_size=batch_size)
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
    if entries is not None:
        report["split"] = split
        report["per_style"] = {
            style: score([s for s in samples if entries[s.session_id].style == style])
            for style in sorted({entries[s.session_id].style for s in samples})
        }
    majority = metadata.get("majority_class")
    report["majority_baseline"] = constant_metrics(samples, Steering(majority)) if majority else None
    return report


def write_report(path: Path, report: dict) -> None:
    """Write a JSON report atomically (temporary file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
