"""Move one exported Mesen session into data/raw/<session_id>/.

Usage (from the repository root):
    python scripts/move_session.py                      # asks for the session ID
    python scripts/move_session.py player1_mariocircuit1_005
    python scripts/move_session.py <id> --source "C:/path/to/export_session"

The Mesen export folder is found automatically on Windows. On other systems,
or if it is somewhere else, pass --source or set MESEN_EXPORT_DIR.
"""

import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = REPO_ROOT / "data" / "raw"

# MesenCE 2.2 uses a "MesenCE" data folder; older Mesen 2 releases used "Mesen2".
CANDIDATE_SOURCES = [
    base / name / "LuaScriptData" / "export_session"
    for name in ("MesenCE", "Mesen2")
    for base in (
        Path.home() / "Documents",
        Path.home() / "Library" / "Application Support",
        Path.home() / ".config",
    )
]


def find_source(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    if os.environ.get("MESEN_EXPORT_DIR"):
        return Path(os.environ["MESEN_EXPORT_DIR"]).expanduser()
    for candidate in CANDIDATE_SOURCES:
        if candidate.is_dir():
            return candidate
    sys.exit("Could not find Mesen's export folder. Pass it with --source "
             "(the folder shown in the 'Export started:' log line).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Move an exported session into data/raw/<id>/")
    parser.add_argument("session_id", nargs="?", help="e.g. player1_mariocircuit1_005")
    parser.add_argument("--source", help="Mesen export folder (default: auto-detect)")
    args = parser.parse_args()

    session_id = (args.session_id or input("Session ID: ")).strip()
    if not re.fullmatch(r"[\w-]+", session_id):
        sys.exit("Session ID must contain only letters, digits, underscores or hyphens.")

    source = find_source(args.source)
    manifest = source / f"{session_id}_manifest.csv"
    frames = sorted(source.glob(f"{session_id}_frame_*.png"))
    if not manifest.is_file():
        sys.exit(f"No manifest for '{session_id}' in {source}. Check the ID or the export folder.")

    destination = DATA_RAW / session_id
    if destination.exists() and any(destination.iterdir()):
        sys.exit(f"{destination} already contains files. Nothing was moved.")
    destination.mkdir(parents=True, exist_ok=True)

    with manifest.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    expected = {row["frame_path"] for row in rows}
    found = {path.name for path in frames}

    for path in [manifest, *frames]:
        shutil.move(str(path), str(destination / path.name))

    print(f"Moved {len(frames)} frames and the manifest to {destination}")
    missing = expected - found
    extra = found - expected
    if missing:
        print(f"WARNING: {len(missing)} frames listed in the manifest were not found, e.g. {sorted(missing)[0]}")
    if extra:
        print(f"WARNING: {len(extra)} frames are not listed in the manifest, e.g. {sorted(extra)[0]}")
    if not missing and not extra:
        print(f"Check OK: {len(rows)} manifest rows match {len(frames)} frames.")


if __name__ == "__main__":
    main()
