"""Read recording manifests and split data without session leakage."""

from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path
import random

from kart_assist.labels import Steering


@dataclass(frozen=True)
class FrameSample:
    session_id: str
    frame_index: int
    image_path: Path
    steering: Steering


def load_samples(source: Path) -> list[FrameSample]:
    """Load a single manifest or every *_manifest.csv under a directory."""
    manifests = sorted(source.rglob("*_manifest.csv")) if source.is_dir() else [source]
    if not manifests:
        raise ValueError(f"No recording manifests found under {source}")

    samples = []
    seen = set()
    required = {"session_id", "frame_index", "frame_path", "steering"}

    for manifest in manifests:
        with manifest.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{manifest}: missing required manifest columns")

            for line, row in enumerate(reader, start=2):
                try:
                    session_id = row["session_id"].strip()
                    frame_index = int(row["frame_index"])
                    relative_path = Path(row["frame_path"])
                    image_path = manifest.parent / relative_path
                    steering = Steering(row["steering"].strip().lower())
                    if not session_id or frame_index < 0 or relative_path.is_absolute() or ".." in relative_path.parts:
                        raise ValueError("Invalid session ID, frame index or image path")
                    if not image_path.is_file():
                        raise ValueError(f"Missing screenshot: {image_path}")
                    key = (session_id, frame_index)
                    if key in seen:
                        raise ValueError(f"Duplicate session/frame: {key}")
                except (TypeError, AttributeError, ValueError) as exc:
                    raise ValueError(f"{manifest}:{line}: {exc}") from exc

                seen.add(key)
                samples.append(FrameSample(session_id, frame_index, image_path, steering))

    if not samples:
        raise ValueError("The manifests contain no samples.")
    return samples


def split_by_session(
    samples: list[FrameSample], validation_fraction: float, seed: int
) -> tuple[list[FrameSample], list[FrameSample]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1.")

    sessions = sorted({sample.session_id for sample in samples})
    if len(sessions) < 2:
        raise ValueError("At least two distinct recording sessions are required.")

    random.Random(seed).shuffle(sessions)
    validation_count = min(len(sessions) - 1, max(1, round(len(sessions) * validation_fraction)))
    validation_sessions = set(sessions[:validation_count])

    training = [sample for sample in samples if sample.session_id not in validation_sessions]
    validation = [sample for sample in samples if sample.session_id in validation_sessions]
    return training, validation


def summarize(samples: list[FrameSample]) -> dict:
    counts = Counter(sample.steering.value for sample in samples)
    return {
        "frames": len(samples),
        "sessions": len({sample.session_id for sample in samples}),
        "class_counts": {label.value: counts[label.value] for label in Steering},
    }



def audit_images(samples: list[FrameSample]) -> dict:
    """Decode every image and flag identical files reused across sessions."""
    import hashlib
    from PIL import Image

    dimensions = Counter()
    hashes = {}
    duplicates = []
    for sample in samples:
        try:
            with Image.open(sample.image_path) as image:
                image.load()
                dimensions[f"{image.width}x{image.height}"] += 1
        except (OSError, ValueError) as exc:
            raise ValueError(f"Unreadable screenshot {sample.image_path}: {exc}") from exc
        digest = hashlib.sha256(sample.image_path.read_bytes()).hexdigest()
        previous = hashes.get(digest)
        if previous is not None and previous.session_id != sample.session_id:
            duplicates.append({"first": str(previous.image_path), "duplicate": str(sample.image_path)})
        else:
            hashes.setdefault(digest, sample)
    return {
        "image_dimensions": dict(sorted(dimensions.items())),
        "cross_session_duplicate_images": duplicates,
        "per_session": {
            session: summarize([sample for sample in samples if sample.session_id == session])
            for session in sorted({sample.session_id for sample in samples})
        },
    }
