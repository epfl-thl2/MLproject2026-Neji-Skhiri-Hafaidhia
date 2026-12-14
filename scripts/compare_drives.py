"""Collect every driving test (runs/drive/**/*.summary.json) into one table.

Usage (from the repository root, in WSL or Windows):
    python scripts/compare_drives.py                 # sorted by race time, fastest first
    python scripts/compare_drives.py --csv drives.csv  # also save the table

Each row is one drive_retro.py run. Unfinished races are listed last with how far
they got. The validation macro-F1 comes from models/<model>.metrics.json when it
exists (the model name is the summary file name).
"""

import argparse
import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def minutes(seconds) -> str:
    if seconds is None:
        return "-"
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def validation_f1(model: str, models: Path):
    path = models / f"{model}.metrics.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    best = data.get("best_validation") or data.get("validation") or {}
    return best.get("macro_f1")


def main() -> None:
    parser = argparse.ArgumentParser(description="One table of all driving tests")
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs" / "drive")
    parser.add_argument("--models", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--csv", type=Path, help="Also write the table to this CSV file")
    args = parser.parse_args()

    rows = []
    for path in sorted(args.runs.rglob("*.summary.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        model = path.name.removesuffix(".summary.json")
        folder = path.parent.relative_to(args.runs).as_posix()
        f1 = validation_f1(model, args.models)
        rows.append({
            "model": model,
            "controller": folder if folder != "." else (s.get("controller") or "raw"),
            "finished": bool(s.get("finished")),
            "race_time_s": s.get("race_time_s"),
            "laps": ", ".join(f"{t:.1f}" for t in s.get("lap_times_s", [])),
            "progress": f"{s.get('progress_checkpoints', '?')}/150",
            "wall_contacts": s.get("wall_contacts"),
            "off_road": s.get("time_off_road_share"),
            "val_f1": f1,
        })
    if not rows:
        raise SystemExit(f"No driving summaries found under {args.runs}")

    rows.sort(key=lambda r: (not r["finished"], r["race_time_s"] or 1e9))
    header = f"{'model':28} {'run':16} {'time':>7} {'walls':>5} {'off road':>8} {'val F1':>6}  laps (s)"
    print(header)
    print("-" * len(header))
    for r in rows:
        time = minutes(r["race_time_s"]) if r["finished"] else f"DNF {r['progress']}"
        off = f"{100 * r['off_road']:.0f}%" if r["off_road"] is not None else "-"
        f1 = f"{r['val_f1']:.3f}" if r["val_f1"] is not None else "-"
        print(f"{r['model'][:28]:28} {r['controller'][:16]:16} {time:>7} {r['wall_contacts']!s:>5} "
              f"{off:>8} {f1:>6}  {r['laps']}")
    print("\nHuman reference: 1:14.05 (best recorded race).")

    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {args.csv}")


if __name__ == "__main__":
    main()
