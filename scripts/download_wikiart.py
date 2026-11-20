#!/usr/bin/env python3
"""Download a resumable, size-bounded WikiArt subset from Hugging Face.

The output is portable: images/ plus manifest.csv with paths relative to --output.
No Kaggle or Colab APIs are used. The Hugging Face dataset is streamed, so a
small subset does not require downloading the complete collection. Downloads
can resume by re-running the same command; the remote stream may be reread.

WikiArt's dataset card states non-commercial research only; check use rights.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from PIL import Image, UnidentifiedImageError

FIELDS = ["source", "object_id", "painting_id", "path", "width", "height",
          "artist", "genre", "style", "rights", "dataset", "revision", "stream_index"]
DATASET = "huggan/wikiart"
CONFIG_FILE = ".wikiart_download.json"
RIGHTS = "WikiArt: non-commercial research; verify source rights"


def is_image(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        with Image.open(path) as img:
            if min(img.size) < 1:
                return False
            img.verify()
        return True
    except (OSError, ValueError, UnidentifiedImageError):
        return False


def read_manifest(path: Path, root: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rel = Path(row.get("path", ""))
                key = row.get("object_id", "")
                if key and not rel.is_absolute() and ".." not in rel.parts and is_image(root / rel):
                    rows[key] = {k: row.get(k, "") for k in FIELDS}
    return rows


def save_manifest(path: Path, rows: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for key in sorted(rows, key=lambda k: int(rows[k]["stream_index"])):
            writer.writerow(rows[key])
    os.replace(temp, path)


def label_name(features, name: str, value) -> str:
    if value is None:
        return ""
    feature = (features or {}).get(name) if hasattr(features, "get") else None
    if feature is not None and hasattr(feature, "int2str") and isinstance(value, int):
        try:
            return feature.int2str(value)
        except (ValueError, KeyError, IndexError):
            pass
    return str(value)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("data/raw/wikiart"))
    p.add_argument("--dataset", default=DATASET, help="Hugging Face dataset ID")
    p.add_argument("--revision", default="main", help="Pin a commit SHA for reproducibility")
    p.add_argument("--limit", type=int, default=300, help="Number of successful images (0 = all)")
    p.add_argument("--start-index", type=int, default=0, help="Skip this many stream records first")
    p.add_argument("--shuffle-buffer", type=int, default=0,
                   help="Optional deterministic streaming shuffle buffer, e.g. 300; 0 = original order")
    p.add_argument("--seed", type=int, default=42, help="Seed for optional stream shuffle")
    p.add_argument("--min-side", type=int, default=256,
                   help="Skip images whose original shorter side is smaller")
    p.add_argument("--max-side", type=int, default=1536,
                   help="Downscale so neither output dimension exceeds this")
    p.add_argument("--force", action="store_true", help="Regenerate previously saved images (same config)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if (args.limit < 0 or args.start_index < 0 or args.min_side < 1 or
            args.max_side < 1 or args.shuffle_buffer < 0):
        print("Invalid arguments: limits/index/buffer must be >= 0; sides >= 1", file=sys.stderr)
        return 2
    root = args.output.expanduser().resolve()
    if root == Path("/kaggle/input") or Path("/kaggle/input") in root.parents:
        print("/kaggle/input is read-only; choose /kaggle/working/...", file=sys.stderr)
        return 2
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.csv"
    config_file = root / CONFIG_FILE
    config = {"dataset": args.dataset, "revision": args.revision, "seed": args.seed,
              "shuffle_buffer": args.shuffle_buffer, "start_index": args.start_index,
              "min_side": args.min_side, "max_side": args.max_side}
    if config_file.exists():
        try:
            prior = json.loads(config_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print("Invalid configuration marker: choose a new --output", file=sys.stderr)
            return 2
        if prior != config:
            print("Existing WikiArt output uses different parameters. Choose a new --output "
                  "to avoid mixing image IDs and preprocessing configurations.", file=sys.stderr)
            return 2
    elif manifest.exists():
        print("Existing manifest without configuration marker. Choose a new --output.", file=sys.stderr)
        return 2
    else:
        config_file.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    rows = {} if args.force else read_manifest(manifest, root)
    if args.limit and len(rows) >= args.limit:
        print(f"Already have {len(rows)} valid images at {root}. DATA_ROOT={root}")
        return 0

    try:
        from datasets import load_dataset
    except ImportError:
        print("Install Hugging Face datasets: python -m pip install datasets pillow", file=sys.stderr)
        return 2

    try:
        dataset = load_dataset(args.dataset, split="train", streaming=True, revision=args.revision)
        if args.shuffle_buffer:
            dataset = dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
        if args.start_index:
            dataset = dataset.skip(args.start_index)
        features = dataset.features
        processed = 0
        added = 0
        for i, sample in enumerate(dataset, start=args.start_index):
            processed += 1
            key = f"wikiart_{i:08d}"
            if key in rows and not args.force:
                if args.limit and len(rows) >= args.limit:
                    break
                continue
            try:
                raw = sample["image"]
                if not isinstance(raw, Image.Image):
                    raise ValueError("Row has no decoded PIL image")
                if min(raw.size) < args.min_side:
                    continue
                img = raw.convert("RGB")
                img.thumbnail((args.max_side, args.max_side), Image.Resampling.LANCZOS)
                rel = Path("images") / f"{key}.jpg"
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                temp = dest.with_name(dest.name + ".part")
                img.save(temp, format="JPEG", quality=93, subsampling=0)
                os.replace(temp, dest)
                rows[key] = {
                    "source": "wikiart", "object_id": key, "painting_id": key,
                    "path": rel.as_posix(), "width": str(img.width), "height": str(img.height),
                    "artist": label_name(features, "artist", sample.get("artist")),
                    "genre": label_name(features, "genre", sample.get("genre")),
                    "style": label_name(features, "style", sample.get("style")),
                    "rights": RIGHTS, "dataset": args.dataset,
                    "revision": args.revision, "stream_index": str(i),
                }
                added += 1
            except (OSError, ValueError, KeyError, UnidentifiedImageError) as exc:
                print(f"Skipping streamed row {i}: {exc}", file=sys.stderr)
            if processed % 10 == 0:
                save_manifest(manifest, rows)
                print(f"Processed {processed} stream rows; {len(rows)} images saved", flush=True)
            if args.limit and len(rows) >= args.limit:
                break
    except Exception as exc:
        save_manifest(manifest, rows)
        print(f"Streaming interrupted: {type(exc).__name__}: {exc}\n"
              "Partial output is saved. Re-run the same command to resume.", file=sys.stderr)
        return 1

    save_manifest(manifest, rows)
    print(f"Saved {len(rows)} WikiArt images ({added} newly saved) to {root}")
    print(f"Manifest: {manifest}\nDATA_ROOT={root}")
    if not rows:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
