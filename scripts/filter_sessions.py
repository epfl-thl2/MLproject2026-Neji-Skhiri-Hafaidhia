"""Remove countdown and post-finish frames, writing cleaned sessions to data/processed/.

Usage (from the repository root):
    python scripts/filter_sessions.py            # processes new sessions only
    python scripts/filter_sessions.py --force    # rebuilds every session

A frame is kept only while the race timer is running. The timer (top-right,
pure-white digits) is compared with the previous sampled frame: during the
countdown and after the finish it does not change. Only the main block of
running frames is kept: menus and post-finish screens can contain changing
white pixels in the timer area, and those isolated frames are dropped.
data/raw/ is never modified.
Kept screenshots are hard-linked into data/processed/ when possible (no extra
disk space), otherwise copied.

Assumes Time Trial screenshots of 256 x 224 with the standard 1P timer position.
"""

import argparse
import csv
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
TIMER_BOX = (174, 5, 244, 23)   # left, top, right, bottom of the timer digits
WHITE_LEVEL = 230               # digit pixels are pure white (255, 255, 255)
MAX_CHANGED_PIXELS = 4          # a ticking timer changes 25+ pixels
MAX_GAP = 10                    # sampled frames (about 1 s at stride 6) a race block may skip


def timer_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.size != (256, 224):
            raise ValueError(f"{path.name}: expected 256x224, got {image.size[0]}x{image.size[1]}")
        pixels = np.asarray(image.convert("RGB").crop(TIMER_BOX))
    return (pixels > WHITE_LEVEL).all(axis=2)


def changed(a: np.ndarray, b: np.ndarray) -> bool:
    return int((a ^ b).sum()) > MAX_CHANGED_PIXELS


def main_block(running: list[bool]) -> tuple[int, int] | None:
    """First and last index of the largest block of running frames.

    Running frames separated by at most MAX_GAP non-running frames belong to the
    same block. Isolated detections in menus or after the finish form small
    separate blocks and are discarded.
    """
    blocks = []  # (count, start, end)
    count = start = end = None
    for i, is_running in enumerate(running):
        if not is_running:
            continue
        if end is not None and i - end - 1 <= MAX_GAP:
            end, count = i, count + 1
        else:
            if end is not None:
                blocks.append((count, start, end))
            count, start, end = 1, i, i
    if end is not None:
        blocks.append((count, start, end))
    if not blocks:
        return None
    _, start, end = max(blocks)
    return start, end


def place(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def process(manifest: Path, out_root: Path) -> tuple[int, int, int, int, int]:
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = sorted(reader, key=lambda row: int(row["frame_index"]))
    if not rows:
        raise ValueError(f"{manifest}: empty manifest")

    masks = [timer_mask(manifest.parent / row["frame_path"]) for row in rows]
    running = []
    for i, mask in enumerate(masks):
        if i > 0:
            running.append(changed(mask, masks[i - 1]))
        else:
            running.append(len(masks) > 1 and changed(mask, masks[1]))

    block = main_block(running)
    running = [block is not None and block[0] <= i <= block[1] and keep
               for i, keep in enumerate(running)]

    kept = [row for row, keep in zip(rows, running) if keep]
    first = running.index(True) if any(running) else len(rows)
    last = len(rows) - 1 - running[::-1].index(True) if any(running) else -1
    lead, trail = first, len(rows) - 1 - last
    middle = len(rows) - len(kept) - lead - trail

    session_id = rows[0]["session_id"]
    destination = out_root / session_id
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    for row in kept:
        place(manifest.parent / row["frame_path"], destination / row["frame_path"])
    with (destination / manifest.name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)
    return len(rows), len(kept), lead, trail, middle


def main() -> None:
    parser = argparse.ArgumentParser(description="Keep only frames where the race timer is running")
    parser.add_argument("--raw", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument("--force", action="store_true", help="Rebuild sessions already in the output folder")
    args = parser.parse_args()

    manifests = sorted(args.raw.rglob("*_manifest.csv"))
    if not manifests:
        raise SystemExit(f"No manifests found under {args.raw}")

    total_before = total_after = 0
    for manifest in manifests:
        session_id = manifest.name.removesuffix("_manifest.csv")
        if (args.out / session_id).exists() and not args.force:
            print(f"{session_id}: already processed (use --force to rebuild)")
            continue
        before, after, lead, trail, middle = process(manifest, args.out)
        total_before += before
        total_after += after
        note = f", {middle} mid-race (paused?)" if middle else ""
        print(f"{session_id}: kept {after}/{before} "
              f"(removed {lead} at start, {trail} at end{note})")
    if total_before:
        print(f"Total: kept {total_after}/{total_before} frames in {args.out}")


if __name__ == "__main__":
    main()
