#!/usr/bin/env python3
"""Create reproducible painting-level train/val/test manifests across art sources.

Does NOT create image patches, synthetic damage or guessed Kaggle image pairs.
It keeps all rows with a shared painting ID (and identical image-file bytes)
in the same split. A verified pair list can explicitly supply damaged/clean
correspondences; optional group overrides link painting variants across sources.

Manifests contain paths RELATIVE to a source root. At runtime, dataset.py is
passed a mapping such as {"wikiart": "data/raw/wikiart", "nga": "data/raw/nga"}.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
FIELDS = ["split", "source", "kind", "painting_id", "image_id", "path",
          "target_path", "title", "artist"]
CLEAN = {"clean", "undamaged", "original", "pristine", "restored", "groundtruth",
         "gt", "target", "trainb", "testb", "valb"}
DAMAGED = {"damaged", "damage", "degraded", "unrestored", "cracked", "scratched",
           "corrupted", "noisy", "traina", "testa", "vala"}


def as_relative(text: str) -> str:
    path = Path(text.strip())
    if not text.strip() or path.is_absolute() or ".." in path.parts or path == Path("."):
        raise ValueError(f"Expected a non-empty relative path, got: {text!r}")
    return path.as_posix()


def valid_path(root: Path, rel: str) -> bool:
    return (root / rel).is_file() and (root / rel).suffix.lower() in EXTENSIONS


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_manifest(source: str, root: Path, skipped: list[str]) -> list[dict[str, str]]:
    path = root / "manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{source} manifest not found: {path}. Run its downloader first.")
    result = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for raw in csv.DictReader(f):
            try:
                rel = as_relative(raw.get("path", ""))
            except ValueError:
                skipped.append(f"{source}: invalid manifest path {raw.get('path', '')!r}")
                continue
            if not valid_path(root, rel):
                skipped.append(f"{source}: missing/non-image path {rel}")
                continue
            oid = (raw.get("painting_id") or raw.get("object_id") or Path(rel).stem).strip()
            if not oid:
                skipped.append(f"{source}: no painting ID for {rel}")
                continue
            result.append({
                "source": source, "kind": "clean", "painting_id": f"{source}:{oid}",
                "image_id": f"{source}:{oid}", "path": rel, "target_path": "",
                "title": raw.get("title", ""), "artist": raw.get("artist", ""),
            })
    return result


def infer_kind(rel: str) -> str:
    """Infer ONLY image type from naming; never infer matched training pairs."""
    parts = Path(rel).parts
    def label(segment: str) -> str:
        chunks = {x for x in re.split(r"[^a-z0-9]+", segment.casefold()) if x}
        clean = bool(chunks & CLEAN)
        damaged = bool(chunks & DAMAGED)
        return "unknown" if clean == damaged else "clean" if clean else "damaged"
    for segment in reversed(parts[:-1]):
        out = label(segment)
        if out != "unknown":
            return out
    return label(Path(rel).stem)


def kaggle_paired_records(root: Path, pairs_csv: Path | None) -> tuple[list[dict[str, str]], set[str]]:
    if pairs_csv is None:
        return [], set()
    if not pairs_csv.is_file():
        raise FileNotFoundError(pairs_csv)
    records = []
    used: set[str] = set()
    with pairs_csv.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"painting_id", "damaged_path", "clean_path"}.issubset(reader.fieldnames):
            raise ValueError("--kaggle-pairs CSV must have painting_id,damaged_path,clean_path")
        for lineno, row in enumerate(reader, start=2):
            painting = (row.get("painting_id") or "").strip()
            if not painting:
                raise ValueError(f"Pair CSV row {lineno} has no painting_id")
            damaged = as_relative(row["damaged_path"])
            clean = as_relative(row["clean_path"])
            if damaged == clean:
                raise ValueError(f"Pair CSV row {lineno} uses the same file twice")
            for rel in (damaged, clean):
                if not valid_path(root, rel):
                    raise FileNotFoundError(f"Pair CSV row {lineno}: {root / rel} missing or non-image")
            if damaged in used:
                raise ValueError(f"Damaged file paired more than once: {damaged}")
            used.update((damaged, clean))
            records.append({
                "source": "kaggle", "kind": "paired", "painting_id": f"kaggle:{painting}",
                "image_id": f"kaggle:{hashlib.sha256(damaged.encode()).hexdigest()[:16]}",
                "path": damaged, "target_path": clean, "title": "", "artist": "",
            })
    return records, used


def scan_kaggle(root: Path, pairs_csv: Path | None,
                unclassified: list[dict[str, str]]) -> list[dict[str, str]]:
    paired, used = kaggle_paired_records(root, pairs_csv)
    records = list(paired)
    for file in sorted(root.rglob("*")):
        if not file.is_file() or file.suffix.lower() not in EXTENSIONS:
            continue
        rel = file.relative_to(root).as_posix()
        if rel in used:
            continue
        kind = infer_kind(rel)
        if kind == "unknown":
            unclassified.append({"source": "kaggle", "path": rel,
                                 "reason": "No unambiguous clean/damaged label in path"})
            continue
        # Files without a verified common painting_id are conservatively distinct.
        # No train/target pair is inferred from filenames.
        inferred_id = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:16]
        records.append({
            "source": "kaggle", "kind": kind,
            "painting_id": f"kaggle:file:{inferred_id}",
            "image_id": f"kaggle:{inferred_id}", "path": rel,
            "target_path": "", "title": "", "artist": "",
        })
    return records


def read_overrides(path: Path | None) -> dict[tuple[str, str], str]:
    """Users must group different photographs/versions of the same painting."""
    overrides: dict[tuple[str, str], str] = {}
    if path is None:
        return overrides
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"source", "path", "painting_id"}.issubset(reader.fieldnames):
            raise ValueError("--group-overrides CSV requires source,path,painting_id")
        for row in reader:
            key = (row["source"].strip().lower(), as_relative(row["path"]))
            group = row["painting_id"].strip()
            if not group:
                raise ValueError(f"Missing painting_id override for {key}")
            overrides[key] = f"manual:{group}"  # same ID can join records from multiple sources
    return overrides


class DSU:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: str, b: str) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)  # stable canonical ID


def group_records(records: list[dict[str, str]], roots: dict[str, Path],
                  overrides: dict[tuple[str, str], str], dedup: bool) -> None:
    """Unify manual painting groups and byte-identical files across all sources."""
    groups = DSU()
    file_hash_owner: dict[str, str] = {}
    digest_cache: dict[tuple[str, str], str] = {}
    for row in records:
        original = row["painting_id"]
        groups.find(original)
        for rel in (row["path"], row["target_path"]):
            if not rel:
                continue
            override = overrides.get((row["source"], rel))
            if override:
                groups.union(original, override)
            if dedup:
                key = (row["source"], rel)
                if key not in digest_cache:
                    digest_cache[key] = sha256(roots[row["source"]] / rel)
                digest = digest_cache[key]
                if digest in file_hash_owner:
                    groups.union(original, file_hash_owner[digest])
                else:
                    file_hash_owner[digest] = original
    for row in records:
        row["painting_id"] = groups.find(row["painting_id"])


def assign_splits(records: list[dict[str, str]], seed: int,
                  train_frac: float, val_frac: float,
                  prior: dict[str, str] | None = None) -> dict[str, str]:
    """Map each painting to a split, by hashing its id rather than shuffling.

    A painting's split depends only on its own id and the seed, so adding more
    source images later leaves every existing painting where it is. Shuffling a
    sorted list instead would reshuffle everything whenever the corpus grew,
    silently moving paintings between train and test and invalidating any
    measurement taken against the previous manifest.

    The fractions are therefore approximate rather than exact counts: hashing
    gives each painting an independent draw, so the realised split sizes vary by
    a little around train_frac / val_frac.

    ``prior`` pins paintings that already have an assignment, so switching to
    this function, or regrouping, does not move anything that was already placed.
    """
    prior = prior or {}
    mapping = {}
    for group in sorted({r["painting_id"] for r in records}):
        if group in prior:
            mapping[group] = prior[group]          # never move a painting already assigned
            continue
        digest = hashlib.sha256(f"{seed}|{group}".encode()).digest()[:8]
        point = int.from_bytes(digest, "big") / 2**64
        mapping[group] = ("train" if point < train_frac
                          else "val" if point < train_frac + val_frac
                          else "test")
    return mapping


def read_prior_splits(path: Path) -> dict[str, str]:
    """Existing painting -> split assignments, so a rebuild never moves them."""
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"painting_id", "split"}.issubset(reader.fieldnames):
            return {}
        return {r["painting_id"]: r["split"] for r in reader if r.get("split")}


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wikiart", type=Path, help="WikiArt downloader output root")
    p.add_argument("--nga", type=Path, help="NGA downloader output root")
    p.add_argument("--kaggle", type=Path, help="Downloaded or /kaggle/input mounted directory")
    p.add_argument("--kaggle-pairs", type=Path,
                   help="Manually VERIFIED CSV with painting_id,damaged_path,clean_path")
    p.add_argument("--group-overrides", type=Path,
                   help="CSV with source,path,painting_id for matching source image identities")
    p.add_argument("--output", type=Path, default=Path("data/splits"))
    p.add_argument("--train", type=float, default=0.8)
    p.add_argument("--val", type=float, default=0.1)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-exact-dedup", action="store_true",
                   help="Skip SHA256 grouping of byte-identical images across sources")
    p.add_argument("--force", action="store_true", help="Overwrite existing split files")
    p.add_argument("--dry-run", action="store_true", help="Count records without creating manifests")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not any((args.wikiart, args.nga, args.kaggle)):
        print("Supply one or more of --wikiart, --nga, --kaggle", file=sys.stderr)
        return 2
    if any(x < 0 or x > 1 for x in (args.train, args.val, args.test)) or not abs(
            args.train + args.val + args.test - 1.0) < 1e-8:
        print("--train + --val + --test must equal 1 and be nonnegative", file=sys.stderr)
        return 2
    roots = {k: p.expanduser().resolve() for k, p in
             (("wikiart", args.wikiart), ("nga", args.nga), ("kaggle", args.kaggle)) if p is not None}
    if any(not p.is_dir() for p in roots.values()):
        print(f"One or more dataset roots do not exist: {roots}", file=sys.stderr)
        return 2
    root_out = args.output.expanduser().resolve()
    if root_out == Path("/kaggle/input") or Path("/kaggle/input") in root_out.parents:
        print("Cannot write split files in read-only /kaggle/input", file=sys.stderr)
        return 2
    output_paths = [root_out / f"{s}.csv" for s in ("train", "val", "test")]
    output_paths += [root_out / "all.csv", root_out / "unclassified.csv", root_out / "summary.json"]
    if not args.dry_run and not args.force and any(p.exists() for p in output_paths):
        print(f"Split files already exist in {root_out}. Pass --force only if you intend to "
              "replace your fixed evaluation splits.", file=sys.stderr)
        return 2
    skipped: list[str] = []
    unclassified: list[dict[str, str]] = []
    try:
        records: list[dict[str, str]] = []
        if "wikiart" in roots:
            records.extend(source_manifest("wikiart", roots["wikiart"], skipped))
        if "nga" in roots:
            records.extend(source_manifest("nga", roots["nga"], skipped))
        if "kaggle" in roots:
            records.extend(scan_kaggle(roots["kaggle"], args.kaggle_pairs, unclassified))
        if not records:
            print("No usable images found. Check the source roots and manifests.", file=sys.stderr)
            return 1
        overrides = read_overrides(args.group_overrides)
        group_records(records, roots, overrides, not args.no_exact_dedup)
    except (OSError, ValueError) as exc:
        print(f"Cannot build split: {exc}", file=sys.stderr)
        return 1

    prior = read_prior_splits(args.output / "all.csv")
    mapping = assign_splits(records, args.seed, args.train, args.val, prior)
    for row in records:
        row["split"] = mapping[row["painting_id"]]
    records.sort(key=lambda r: (r["split"], r["source"], r["path"]))
    counts = Counter(r["split"] for r in records)
    groups = Counter(mapping.values())
    types = Counter(f"{r['source']}:{r['kind']}" for r in records)
    summary = {
        "seed": args.seed, "ratios": {"train": args.train, "val": args.val,
                                      "test": args.test},
        "total_images": len(records), "total_paintings": len(mapping),
        "images_per_split": dict(counts), "paintings_per_split": dict(groups),
        "images_by_source_and_kind": dict(types),
        "unclassified_kaggle_images": len(unclassified),
        "skipped_invalid_records": len(skipped),
        "exact_byte_deduplication": not args.no_exact_dedup,
        "note": "Group by painting before patching. SHA256 cannot find rescaled/edited duplicates. "
                "Pair mappings must be manually verified and spatially aligned.",
    }
    print(json.dumps(summary, indent=2))
    if skipped:
        print("Skipped examples:\n" + "\n".join(skipped[:10]), file=sys.stderr)
    if unclassified:
        print(f"WARNING: {len(unclassified)} Kaggle images were not identifiable as "
              "damaged or clean; see unclassified.csv", file=sys.stderr)
    if args.dry_run:
        return 0
    root_out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        write_csv(root_out / f"{split}.csv", [r for r in records if r["split"] == split], FIELDS)
    write_csv(root_out / "all.csv", records, FIELDS)
    write_csv(root_out / "unclassified.csv", unclassified, ["source", "path", "reason"])
    (root_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote split manifests to {root_out} (use --force to regenerate)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
