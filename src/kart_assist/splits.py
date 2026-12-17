"""Fixed train/validation/test assignment of whole recording sessions.

The assignment lives in a CSV file kept in git (data/splits.csv), so every
copy of the repository trains and evaluates on the same split, and a session never changes
split once assigned. New sessions are assigned by a fixed rule: within each
(driver, style) group, sessions take turns through CYCLE in the order they are
added. This spreads every kind of race over all three splits (about 67% train,
17% validation, 17% test) without anyone choosing by hand.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

SPLITS = ("train", "validation", "test")
CYCLE = ("train", "validation", "train", "test", "train", "train")
FIELDS = ("session_id", "split", "driver", "style")


@dataclass(frozen=True)
class SplitEntry:
    """One session's split, driver and style (clean or messy)."""
    session_id: str
    split: str
    driver: str
    style: str


def driver_of(session_id: str) -> str:
    """Driver name: the part of a session ID before the first underscore."""
    return session_id.split("_", 1)[0]


def read_splits(path: Path) -> dict[str, SplitEntry]:
    """Read data/splits.csv into a dict keyed by session ID, with format checks."""
    if not path.is_file():
        raise ValueError(f"Splits file not found: {path}. Run scripts/update_splits.py first.")
    entries = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or set(FIELDS) - set(reader.fieldnames):
            raise ValueError(f"{path}: expected columns {', '.join(FIELDS)}")
        for line, row in enumerate(reader, start=2):
            entry = SplitEntry(*(row[field].strip() for field in FIELDS))
            if not all((entry.session_id, entry.driver, entry.style)):
                raise ValueError(f"{path}:{line}: empty value")
            if entry.split not in SPLITS:
                raise ValueError(f"{path}:{line}: split must be one of {', '.join(SPLITS)}")
            if entry.session_id in entries:
                raise ValueError(f"{path}:{line}: duplicate session {entry.session_id}")
            entries[entry.session_id] = entry
    return entries


def write_splits(path: Path, entries: dict[str, SplitEntry]) -> None:
    """Write the splits file atomically, sorted by session ID."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        for session_id in sorted(entries):
            entry = entries[session_id]
            writer.writerow((entry.session_id, entry.split, entry.driver, entry.style))
    temporary.replace(path)


def add_sessions(entries: dict[str, SplitEntry], new_sessions: dict[str, str]) -> list[SplitEntry]:
    """Assign splits to new sessions (session_id -> style) and add them to entries.

    Existing entries are never changed. Sessions are added in ID order, each
    taking the next position in its (driver, style) group's cycle.
    """
    added = []
    for session_id in sorted(new_sessions):
        if session_id in entries:
            continue
        driver, style = driver_of(session_id), new_sessions[session_id]
        position = sum(1 for e in entries.values() if e.driver == driver and e.style == style)
        entry = SplitEntry(session_id, CYCLE[position % len(CYCLE)], driver, style)
        entries[session_id] = entry
        added.append(entry)
    return added


def partition(samples, entries: dict[str, SplitEntry]):
    """Return (train, validation, test) samples; refuse sessions without a split."""
    unknown = sorted({s.session_id for s in samples} - set(entries))
    if unknown:
        raise ValueError(
            f"Sessions missing from the splits file: {', '.join(unknown)}. "
            "Run scripts/update_splits.py to assign them."
        )
    groups = {split: [] for split in SPLITS}
    for sample in samples:
        groups[entries[sample.session_id].split].append(sample)
    return groups["train"], groups["validation"], groups["test"]
