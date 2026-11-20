#!/usr/bin/env python3
"""Download a Kaggle dataset, or locate an existing mounted/local copy.

No Kaggle notebook APIs required.  Requires the `kaggle` CLI *only* for downloads.
The dataset's original directory layout is deliberately retained: pairing must
be verified by the downstream dataset-inspection/splitting pipeline.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_DATASET = "pes1ug22am047/damaged-and-undamaged-artworks"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
MARKER = ".kaggle_download.json"


def image_count(root: Path) -> int:
    return sum(1 for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a Kaggle dataset, or use a pre-existing local/Kaggle-mounted copy."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET,
                        help="Kaggle owner/dataset-slug (default: artwork dataset from proposal)")
    parser.add_argument("--output", type=Path, default=Path("data/raw/kaggle"),
                        help="Writable output directory for downloaded files")
    parser.add_argument("--existing", type=Path,
                        help="Use an already available dataset directory (e.g. /kaggle/input/...). No download/copy.")
    parser.add_argument("--force", action="store_true",
                        help="Redownload even if a completed download marker exists")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.existing is not None:
        root = args.existing.expanduser().resolve()
        if not root.is_dir():
            print(f"Existing dataset directory not found: {root}", file=sys.stderr)
            return 2
        count = image_count(root)
        if count == 0:
            print(f"No images found under existing directory: {root}", file=sys.stderr)
            return 2
        print(f"Using existing dataset (no download): {root} ({count} image files)")
        print(f"DATA_ROOT={root}")
        return 0

    root = args.output.expanduser().resolve()
    if root == Path("/kaggle/input") or Path("/kaggle/input") in root.parents:
        print("/kaggle/input is read-only. Use --existing for attached datasets, "
              "or --output /kaggle/working/...,", file=sys.stderr)
        return 2

    marker = root / MARKER
    if marker.exists() and not args.force:
        try:
            completed = json.loads(marker.read_text(encoding="utf-8"))
            count = image_count(root)
            if completed.get("dataset") == args.dataset and count:
                print(f"Already downloaded: {root} ({count} image files). Use --force to refresh.")
                print(f"DATA_ROOT={root}")
                return 0
        except (ValueError, OSError):
            pass

    if root.exists() and any(root.iterdir()) and not args.force:
        print(f"{root} contains files without a matching download marker.\n"
              f"Use --existing {root} to reuse those files, or --force to download on top of them.",
              file=sys.stderr)
        return 2

    kaggle = shutil.which("kaggle")
    if not kaggle:
        print("Kaggle CLI not found. Install with: python -m pip install kaggle\n"
              "On your Mac/Linux terminal, authenticate once using: kaggle auth login\n"
              "On a Kaggle notebook, attach the dataset and use --existing instead.",
              file=sys.stderr)
        return 2

    root.mkdir(parents=True, exist_ok=True)
    command = [kaggle, "datasets", "download", args.dataset, "--path", str(root), "--unzip"]
    if args.force:
        command.append("--force")
    print("Downloading dataset using Kaggle CLI...")
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"Kaggle download failed (exit code {exc.returncode}).\n"
              "Check the dataset slug, your Kaggle credentials, and the internet connection.",
              file=sys.stderr)
        return 1

    count = image_count(root)
    if not count:
        print(f"Download finished, but no recognizable image files were found in {root}.", file=sys.stderr)
        return 1

    # Only write a completion marker after the CLI succeeds and images are found.
    marker.write_text(json.dumps({"dataset": args.dataset, "image_count_at_download": count}, indent=2) + "\n",
                      encoding="utf-8")
    print(f"Downloaded {count} image files to {root}")
    print(f"DATA_ROOT={root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
