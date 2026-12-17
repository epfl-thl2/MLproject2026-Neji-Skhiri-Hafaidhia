"""Show where a trained model looks when it decides (Grad-CAM heat maps).

Run from the repository root:
    python scripts/explain.py --checkpoint models/sqrt_shift0.pt
    python scripts/explain.py --checkpoint models/sqrt_shift0.pt --split test --per-race 16
    python scripts/explain.py --checkpoint models/sqrt_shift0.pt --sessions player1_mariocircuit1_005 --mistakes

For each chosen frame, the areas that pushed the model most toward its answer
are coloured red. Frames come from validation races by default (never trained
on). With --mistakes, only frames where the model disagrees with you are shown.

Outputs, in runs/explain/<model>/:
    sheet_<n>.png     grids of frames with heat maps and labels
    attention.csv     per frame: your input, the model's answer, and the share
                      of attention on the kart, the road view and the map
    summary.json      averages per region: attention share, screen share, and
                      their ratio (attention_vs_size > 1 = looked at more than
                      its size; a high value on the kart hints that the model
                      copies the kart's lean instead of reading the road)

Stacked models: the heat map covers all stacked frames together and is drawn on
the current one.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
import torch  # noqa: E402

from kart_assist.dataset import frame_histories  # noqa: E402
from kart_assist.inference import SteeringPredictor  # noqa: E402
from kart_assist.labels import CLASSES  # noqa: E402
from kart_assist.manifest import load_samples, shift_labels  # noqa: E402
from kart_assist.splits import read_splits  # noqa: E402

# Screen regions in a 256 x 224 Time Trial screenshot (the camera follows the kart).
REGIONS = {
    "kart": (106, 68, 150, 108),
    "road_view": (0, 24, 256, 107),   # race view below the timer, kart box excluded below
    "map": (0, 114, 256, 224),
}
COLUMNS, TILE_W, TILE_H = 4, 256, 240


def heat_map(model, tensor: torch.Tensor) -> tuple[np.ndarray, int, float]:
    """Grad-CAM on the last convolution block: (heat map 0..1, class index, confidence)."""
    captured = {}
    hook = model.features[7].register_forward_hook(lambda _m, _i, output: captured.update(a=output))
    try:
        logits = model(tensor)
    finally:
        hook.remove()
    probabilities = logits.softmax(dim=1)[0].detach()
    index = int(probabilities.argmax())
    activations = captured["a"]
    gradients = torch.autograd.grad(logits[0, index], activations)[0]
    cam = torch.relu((gradients.mean(dim=(2, 3), keepdim=True) * activations).sum(dim=1))[0]
    cam = cam.detach().numpy()
    return cam / (cam.max() + 1e-8), index, float(probabilities[index])


def region_shares(heat: np.ndarray) -> dict:
    total = heat.sum() + 1e-8
    shares = {}
    for name, (x0, y0, x1, y1) in REGIONS.items():
        shares[name] = heat[y0:y1, x0:x1].sum()
    kx0, ky0, kx1, ky1 = REGIONS["kart"]
    shares["road_view"] -= heat[max(ky0, 24):min(ky1, 107), kx0:kx1].sum()
    return {name: round(float(value / total), 3) for name, value in shares.items()}


def screen_share(region: str) -> float:
    """Fraction of the screen a region covers (the road view excludes the kart box)."""
    x0, y0, x1, y1 = REGIONS[region]
    area = (x1 - x0) * (y1 - y0)
    if region == "road_view":
        kx0, ky0, kx1, ky1 = REGIONS["kart"]
        area -= (kx1 - kx0) * (min(ky1, 107) - max(ky0, 24))
    return area / (256 * 224)


def tile(image: Image.Image, heat: np.ndarray, title: str, wrong: bool) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    red = np.zeros_like(base)
    red[..., 0] = 255
    alpha = 0.55 * heat[..., None]
    out = Image.fromarray((base * (1 - alpha) + red * alpha).astype(np.uint8))
    canvas = Image.new("RGB", (TILE_W, TILE_H), (0, 0, 0))
    canvas.paste(out, (0, 16))
    ImageDraw.Draw(canvas).text((3, 3), title, fill=(255, 120, 120) if wrong else (255, 255, 0))
    return canvas


def choose_sessions(args, samples) -> list[str]:
    present = sorted({s.session_id for s in samples})
    if args.sessions:
        missing = sorted(set(args.sessions) - set(present))
        if missing:
            raise SystemExit(f"Sessions not found in {args.data}: {', '.join(missing)}")
        return args.sessions
    entries = read_splits(args.splits_file)
    chosen = [s for s in present if s in entries and entries[s].split == args.split]
    if not chosen:
        raise SystemExit(f"No '{args.split}' sessions from {args.splits_file} found in {args.data}")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM heat maps for a trained model")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--splits-file", type=Path, default=Path("data/splits.csv"))
    parser.add_argument("--sessions", nargs="+", help="Explain these sessions instead of a split")
    parser.add_argument("--per-race", type=int, default=12, help="Frames per race, evenly spread")
    parser.add_argument("--mistakes", action="store_true", help="Only frames the model gets wrong")
    parser.add_argument("--out", type=Path, help="Output folder (default runs/explain/<model>)")
    args = parser.parse_args()

    predictor = SteeringPredictor(args.checkpoint, "cpu")
    model = predictor.model.eval()
    config = predictor.metadata.get("config", {})
    samples = shift_labels(load_samples(args.data), config.get("label_shift", 0))
    sessions = choose_sessions(args, samples)
    out = args.out or REPO_ROOT / "runs" / "explain" / args.checkpoint.stem
    out.mkdir(parents=True, exist_ok=True)

    rows, tiles = [], []
    for session in sessions:
        race = sorted((s for s in samples if s.session_id == session), key=lambda s: s.frame_index)
        histories = frame_histories(race, predictor.frames)
        candidates = range(len(race)) if args.mistakes else \
            np.linspace(0, len(race) - 1, min(args.per_race, len(race))).round().astype(int)
        shown = 0
        for i in candidates:
            sample = race[i]
            tensors = []
            for path in histories[i]:
                with Image.open(path) as image:
                    tensors.append(predictor.preprocess(image))
            heat, index, confidence = heat_map(model, torch.cat(tensors).unsqueeze(0))
            answer = CLASSES[index].value
            wrong = answer != sample.steering.value
            if args.mistakes and not wrong:
                continue
            with Image.open(sample.image_path) as image:
                image = image.convert("RGB")
                heat_full = np.asarray(Image.fromarray((heat * 255).astype(np.uint8))
                                       .resize(image.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255
                title = f"{session[-3:]} f{sample.frame_index}: you={sample.steering.value} model={answer} {confidence:.2f}"
                tiles.append(tile(image, heat_full, title, wrong))
            rows.append({"session": session, "frame": sample.frame_index, "you": sample.steering.value,
                         "model": answer, "confidence": round(confidence, 3), **region_shares(heat_full)})
            shown += 1
            if args.mistakes and shown >= args.per_race:
                break

    if not rows:
        raise SystemExit("No frames to show (with --mistakes: the model made no errors on these frames).")
    per_sheet = COLUMNS * 4
    for n in range(0, len(tiles), per_sheet):
        group = tiles[n:n + per_sheet]
        sheet = Image.new("RGB", (COLUMNS * TILE_W, ((len(group) + COLUMNS - 1) // COLUMNS) * TILE_H), (255, 255, 255))
        for k, t in enumerate(group):
            sheet.paste(t, ((k % COLUMNS) * TILE_W, (k // COLUMNS) * TILE_H))
        sheet.save(out / f"sheet_{n // per_sheet + 1}.png")

    with (out / "attention.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    mean = lambda key, subset: round(float(np.mean([r[key] for r in subset])), 3) if subset else None  # noqa: E731
    summary = {
        "checkpoint": str(args.checkpoint),
        "sessions": sessions,
        "frames_explained": len(rows),
        "agreement_with_you": round(sum(r["you"] == r["model"] for r in rows) / len(rows), 3),
        "attention_share": {region: mean(region, rows) for region in REGIONS},
        "screen_share": {region: round(screen_share(region), 3) for region in REGIONS},
        "attention_vs_size": {region: round(mean(region, rows) / screen_share(region), 2) for region in REGIONS},
        "attention_share_when_wrong": {region: mean(region, [r for r in rows if r["you"] != r["model"]])
                                       for region in REGIONS},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
