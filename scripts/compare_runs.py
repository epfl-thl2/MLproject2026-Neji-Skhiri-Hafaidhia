"""Print one comparison table of every training run in models/.

Usage (from the repository root):
    python scripts/compare_runs.py              # all models/*.metrics.json
    python scripts/compare_runs.py --dir models

Runs are sorted by validation macro-F1. Runs validated on a different set of
sessions are marked with "*": their scores are not directly comparable.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def row(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    config, best = report["config"], report["best_validation"]
    by_style = report.get("validation_by_style", {})
    return {
        "run": path.name.removesuffix(".metrics.json"),
        "weights": config.get("class_weighting", "inverse"),
        "shift": config.get("label_shift", 0),
        "stack": config.get("frame_stack", 1),
        "init": "yes" if report.get("initialized_from") else "",
        "epoch": best.get("epoch"),
        "acc": best["accuracy"],
        "F1": best["macro_f1"],
        "F1 L": best["per_class_f1"]["left"],
        "F1 S": best["per_class_f1"]["straight"],
        "F1 R": best["per_class_f1"]["right"],
        "prec R": best["per_class_precision"]["right"],
        "hop F1": best.get("hop", {}).get("f1"),
        "clean": by_style.get("clean", {}).get("macro_f1"),
        "messy": by_style.get("messy", {}).get("macro_f1"),
        "majority": report["majority_baseline"]["macro_f1"],
        "validation": tuple(report["validation_sessions"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare training runs")
    parser.add_argument("--dir", type=Path, default=REPO_ROOT / "models")
    args = parser.parse_args()

    paths = sorted(args.dir.glob("*.metrics.json"), key=lambda path: path.stat().st_mtime)
    rows = [row(path) for path in paths]
    if not rows:
        raise SystemExit(f"No *.metrics.json files in {args.dir}")
    # Reference validation set: the most common one; on a tie, the newest run's.
    counts = Counter(r["validation"] for r in rows)
    usual = max(reversed([r["validation"] for r in rows]), key=lambda v: counts[v])
    rows.sort(key=lambda r: r["F1"], reverse=True)

    columns = ["run", "weights", "shift", "stack", "init", "epoch", "acc", "F1", "F1 L", "F1 S", "F1 R",
               "prec R", "hop F1", "clean", "messy", "majority"]

    def cell(r, c):
        value = r[c]
        if c == "run" and r["validation"] != usual:
            value = f"{value} *"
        if isinstance(value, float):
            return f"{value:.3f}"
        return "-" if value is None else str(value)

    table = [[cell(r, c) for c in columns] for r in rows]
    widths = [max(len(c), *(len(t[i]) for t in table)) for i, c in enumerate(columns)]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    print("  ".join("-" * w for w in widths))
    for t in table:
        print("  ".join(v.ljust(w) for v, w in zip(t, widths)))
    if any(r["validation"] != usual for r in rows):
        print("\n* validated on other sessions than most runs: not directly comparable.")
    print("\nDifferences in F1 below about 0.02 are within run-to-run noise.")


if __name__ == "__main__":
    main()
