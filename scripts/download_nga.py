#!/usr/bin/env python3
"""Download a sample of NGA open-access PAINTING images using official IIIF links.

Official Open Data files are metadata, not image archives:
  https://github.com/NationalGalleryOfArt/opendata
Only images marked openaccess=1 are selected.  The metadata cache and
resumable CSV manifest make the script useful on Mac/Linux/Colab/Kaggle.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import os
import random
import shutil
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, UnidentifiedImageError

# Some NGA metadata fields can be long free-form text.
csv.field_size_limit(16 * 1024 * 1024)

RAW_BASE = "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data"
CSV_FIELDS = ["source", "object_id", "image_uuid", "title", "artist", "path", "image_url",
              "source_width", "source_height", "rights"]
USER_AGENT = "ArtworkRestorationCourseDataset/1.0 (educational image download)"


def fetch(url: str, destination: Path, *, attempts: int, timeout: int) -> None:
    """Stream to a temporary file and atomically rename on successful completion."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    for attempt in range(attempts):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=timeout) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            if temporary.stat().st_size == 0:
                raise OSError("Empty download")
            os.replace(temporary, destination)
            return
        except (OSError, HTTPError, URLError) as exc:
            temporary.unlink(missing_ok=True)
            if attempt == attempts - 1:
                raise RuntimeError(f"Cannot fetch {url}: {exc}") from exc
            delay = min(2 ** attempt, 8)
            # HTTP 429/503 responses may include a server-mandated retry delay.
            # Respect it rather than immediately retrying and increasing pressure.
            if isinstance(exc, HTTPError) and exc.code in (429, 503):
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if retry_after:
                    try:
                        server_delay = max(0.0, float(retry_after))
                    except ValueError:
                        try:
                            server_date = parsedate_to_datetime(retry_after)
                            if server_date.tzinfo is None:
                                server_date = server_date.replace(tzinfo=timezone.utc)
                            server_delay = max(0.0, (server_date - datetime.now(timezone.utc)).total_seconds())
                        except (TypeError, ValueError, OverflowError):
                            server_delay = 0.0
                    delay = max(delay, server_delay)
                print(f"Server returned HTTP {exc.code}; retrying after {delay:.1f}s", file=sys.stderr)
            time.sleep(delay)


def ensure_metadata(cache: Path, *, refresh: bool, attempts: int, timeout: int) -> tuple[Path, Path]:
    cache.mkdir(parents=True, exist_ok=True)
    results = []
    for filename in ("objects.csv", "published_images.csv"):
        dest = cache / filename
        if refresh or not dest.is_file() or dest.stat().st_size == 0:
            print(f"Fetching NGA metadata: {filename} (this CSV may be large)...", flush=True)
            fetch(f"{RAW_BASE}/{filename}", dest, attempts=attempts, timeout=timeout)
        else:
            print(f"Using cached NGA metadata: {dest}")
        results.append(dest)
    return results[0], results[1]


def read_paintings(objects_csv: Path) -> dict[str, dict[str, str]]:
    paintings = {}
    with objects_csv.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"objectid", "classification", "title"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Unexpected objects.csv columns: {reader.fieldnames}")
        for row in reader:
            kind = (row.get("classification") or "").strip().casefold()
            if kind not in {"painting", "paintings"}:
                continue
            object_id = (row.get("objectid") or "").strip()
            if object_id:
                paintings[object_id] = {
                    "title": (row.get("title") or "").strip(),
                    "artist": (row.get("attribution") or "").strip(),
                }
    return paintings


def read_candidates(images_csv: Path, paintings: dict[str, dict[str, str]], min_side: int) -> list[dict[str, str]]:
    """One PRIMARY, open-access image per painting; retains official base URLs."""
    selected = {}
    with images_csv.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"uuid", "iiifurl", "openaccess", "depictstmsobjectid"}
        if not reader.fieldnames or not required.issubset({x.lower() for x in reader.fieldnames}):
            raise ValueError(f"Unexpected published_images.csv columns: {reader.fieldnames}")
        for row in reader:
            # NGA's published field uses camel-case; normalize key names.
            item = {key.lower(): value for key, value in row.items() if key}
            oid = (item.get("depictstmsobjectid") or "").strip()
            if oid not in paintings or (item.get("openaccess") or "").strip() != "1":
                continue
            url = (item.get("iiifurl") or "").strip().rstrip("/")
            if not url.startswith("https://"):
                continue
            if (item.get("viewtype") or "").strip().casefold() != "primary":
                continue
            try:
                width = int(item.get("width") or "0")
                height = int(item.get("height") or "0")
            except ValueError:
                continue
            if min(width, height) < min_side:
                continue
            if oid not in selected:
                selected[oid] = {
                    "object_id": oid,
                    "image_uuid": (item.get("uuid") or "").strip(),
                    "source_width": str(width),
                    "source_height": str(height),
                    "iiif_url": url,
                    **paintings[oid],
                }
    return list(selected.values())


def image_valid(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with Image.open(path) as image:
            if image.format != "JPEG" or min(image.size) == 0:
                return False
            image.verify()
        return True
    except (OSError, UnidentifiedImageError, ValueError):
        return False


def load_manifest(path: Path, root: Path) -> dict[str, dict[str, str]]:
    records = {}
    if not path.is_file():
        return records
    with path.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            oid = (row.get("object_id") or "").strip()
            rel = Path(row.get("path") or "")
            if not oid or rel.is_absolute() or ".." in rel.parts:
                continue
            if image_valid(root / rel):
                records[oid] = {field: row.get(field, "") for field in CSV_FIELDS}
    return records


def save_manifest(path: Path, rows: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for oid in sorted(rows, key=lambda x: int(x) if x.isdecimal() else x):
            writer.writerow(rows[oid])
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download open-access NGA painting images via IIIF.")
    p.add_argument("--output", type=Path, default=Path("data/raw/nga"), help="Destination directory")
    p.add_argument("--cache", type=Path, default=Path("data/cache/nga"), help="NGA CSV metadata cache")
    p.add_argument("--limit", type=int, default=50, help="Total paintings to keep (0 = all eligible)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic candidate order")
    p.add_argument("--min-side", type=int, default=512, help="Minimum source-image shorter side in pixels")
    p.add_argument("--max-side", type=int, default=1024, help="Requested maximum output side in pixels")
    p.add_argument("--refresh-metadata", action="store_true", help="Redownload NGA CSV files")
    p.add_argument("--dry-run", action="store_true", help="Select candidates without downloading images")
    p.add_argument("--delay", type=float, default=0.25, help="Pause between image requests (seconds)")
    p.add_argument("--timeout", type=int, default=60, help="Network timeout per request (seconds)")
    p.add_argument("--retries", type=int, default=3, help="Attempts per request")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.limit < 0 or args.min_side <= 0 or args.max_side <= 0 or args.retries < 1 or args.delay < 0:
        print("Invalid argument: limit >= 0, min/max-side > 0, retries >= 1, delay >= 0", file=sys.stderr)
        return 2

    root = args.output.expanduser().resolve()
    cache = args.cache.expanduser().resolve()
    if root == Path("/kaggle/input") or Path("/kaggle/input") in root.parents:
        print("/kaggle/input is read-only; use --output /kaggle/working/data/raw/nga", file=sys.stderr)
        return 2

    try:
        objects_csv, images_csv = ensure_metadata(cache, refresh=args.refresh_metadata,
                                                  attempts=args.retries, timeout=args.timeout)
        paintings = read_paintings(objects_csv)
        candidates = read_candidates(images_csv, paintings, args.min_side)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Could not prepare NGA metadata: {exc}", file=sys.stderr)
        return 1

    random.Random(args.seed).shuffle(candidates)
    print(f"Found {len(candidates)} eligible open-access primary images of paintings.")
    if args.dry_run:
        for candidate in candidates[:args.limit or len(candidates)][:10]:
            print(f"  NGA object {candidate['object_id']}: {candidate['title']}")
        return 0

    manifest_path = root / "manifest.csv"
    records = load_manifest(manifest_path, root)
    added, failed = 0, 0
    for item in candidates:
        if args.limit and len(records) >= args.limit:
            break
        oid = item["object_id"]
        if oid in records:
            continue
        rel = Path("images") / f"nga_{oid}.jpg"
        destination = root / rel
        # IIIF Image API v2 fit-inside bounding box: preserve aspect ratio, no crop.
        url = f"{item['iiif_url']}/full/!{args.max_side},{args.max_side}/0/default.jpg"
        if not image_valid(destination):
            try:
                fetch(url, destination, attempts=args.retries, timeout=args.timeout)
                if not image_valid(destination):
                    raise RuntimeError("Server response is not a valid JPEG")
            except RuntimeError as exc:
                failed += 1
                destination.unlink(missing_ok=True)
                print(f"  Failed NGA object {oid}: {exc}", file=sys.stderr)
                time.sleep(args.delay)
                continue
            time.sleep(args.delay)
        records[oid] = {
            "source": "NGA", "object_id": oid, "image_uuid": item["image_uuid"],
            "title": item["title"], "artist": item["artist"],
            "path": rel.as_posix(), "image_url": url,
            "source_width": item["source_width"], "source_height": item["source_height"],
            "rights": "NGA Open Access (openaccess=1)",
        }
        added += 1
        if added % 10 == 0:
            save_manifest(manifest_path, records)
            print(f"  Indexed {len(records)} paintings...", flush=True)

    save_manifest(manifest_path, records)
    print(f"Done: {len(records)} images indexed ({added} newly indexed, {failed} failed requests).")
    print(f"Images: {root / 'images'}")
    print(f"Manifest: {manifest_path}")
    print(f"DATA_ROOT={root}")
    if not records:
        print("No images downloaded. Check connectivity and IIIF availability.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
