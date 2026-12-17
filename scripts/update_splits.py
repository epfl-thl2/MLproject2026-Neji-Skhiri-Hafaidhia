"""Add new sessions to data/splits.csv with a fixed train/validation/test assignment.

Usage (from the repository root), after moving new races into data/raw/:
    python scripts/update_splits.py                         # new races, all clean
    python scripts/update_splits.py --messy <id> [<id> ...]  # mark races as messy

Each new session gets its split from a fixed rule (see src/kart_assist/splits.py):
within each driver and style, races take turns through
train, validation, train, test, train, train. Sessions already in the file never
change split. Commit data/splits.csv afterwards so every copy of the repository uses the same split.
"""

import argparse
from collections import Counter
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from kart_assist.splits import SPLITS, SplitEntry, add_sessions, read_splits, write_splits  # noqa: E402


def find_sessions(raw: Path) -> set[str]:
    return {path.name.removesuffix("_manifest.csv") for path in raw.rglob("*_manifest.csv")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Assign new sessions to train/validation/test")
    parser.add_argument("--raw", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--splits", type=Path, default=REPO_ROOT / "data" / "splits.csv")
    parser.add_argument("--messy", nargs="+", default=[], metavar="SESSION_ID",
                        help="Sessions with deliberate mistakes (off-track, wall hits)")
    args = parser.parse_args()

    entries = read_splits(args.splits) if args.splits.exists() else {}
    sessions = find_sessions(args.raw)
    unknown = sorted(set(args.messy) - sessions - set(entries))
    if unknown:
        raise SystemExit(f"Not found in {args.raw} or the splits file: {', '.join(unknown)}")

    # Correct the style of sessions already assigned; their split stays as it is.
    for session_id in args.messy:
        entry = entries.get(session_id)
        if entry is not None and entry.style != "messy":
            entries[session_id] = SplitEntry(entry.session_id, entry.split, entry.driver, "messy")
            print(f"{session_id}: style set to messy (split stays {entry.split})")

    new = {s: ("messy" if s in args.messy else "clean") for s in sessions - set(entries)}
    added = add_sessions(entries, new)
    for entry in added:
        print(f"{entry.session_id}: {entry.split} ({entry.style})")
    if not added:
        print("No new sessions.")
    write_splits(args.splits, entries)

    totals = Counter(entry.split for entry in entries.values())
    print("Totals: " + ", ".join(f"{split} {totals[split]}" for split in SPLITS)
          + f"  ->  {args.splits}")


if __name__ == "__main__":
    main()
