#!/usr/bin/env python3
"""Write a fixed damaged/clean/mask corpus from a split_data.py manifest.

dataset.py damages patches as it loads them, which is what training wants but
not what a frozen benchmark or someone else's pipeline wants. This script
materializes the patches once and records the recipe, the sampled severities
and the seed for each one, so the same corpus can be regenerated anywhere
instead of being copied around.

Output paths are relative to --output and the manifest is directly loadable:

    ArtworkDataset("<output>/manifest.csv", {"synthetic": "<output>"},
                   split="train", mode="paired")

Those rows carry kind=paired because the patches really are aligned, so
dataset.py reports is_real_pair=True for them. They are NOT verified
restoration pairs; source is always "synthetic" and the originating
collection is kept in clean_source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import cast

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.split_data import write_csv
from src.augmentation import RECIPES, DamageSequence
from src.dataset import _aligned_crop, _image, _load_manifest, _root_map

FIELDS = ["split", "source", "kind", "painting_id", "image_id", "path", "target_path",
          "mask_path", "clean_source", "clean_path_in_source", "patch_index", "recipe",
          "severities", "crop_size", "seed"]
SPLITS = ("train", "val", "test")


def patch_rng(row: dict[str, str], patch_index: int, seed: int) -> random.Random:
    """Seed one patch from the manifest alone.

    dataset.py deliberately leaves training randomness to the DataLoader
    workers. An offline corpus has to be reproducible in every split, so the
    seed is derived from the row identity and the patch index instead.
    """
    key = f"{seed}|{row['source']}|{row['image_id']}|{patch_index}".encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))


def resolve_severities(recipe: str, rng: random.Random) -> tuple[tuple[type, float], ...]:
    """Draw one fixed severity per effect so the exact values can be recorded."""
    resolved = []
    for effect, severity in RECIPES[recipe]:
        drawn = rng.uniform(*severity) if isinstance(severity, tuple) else float(severity)
        resolved.append((effect, round(drawn, 4)))
    return tuple(resolved)


def patch_key(row: dict[str, str], patch_index: int) -> str:
    """A filesystem-safe, collision-free name for one patch."""
    digest = hashlib.sha256(row["image_id"].encode()).hexdigest()[:12]
    stem = "".join(c if c.isalnum() else "_" for c in Path(row["path"]).stem)[:40]
    return f"{row['source']}_{stem}_{digest}_p{patch_index}"


def parse_roots(pairs: list[str]) -> dict[str, Path]:
    roots = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Expected --roots source=directory, got {pair!r}")
        source, directory = pair.split("=", 1)
        roots[source.strip().lower()] = directory.strip()
    return _root_map(roots)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True,
                   help="A split_data.py manifest, usually data/splits/all.csv")
    p.add_argument("--roots", nargs="+", required=True, metavar="SOURCE=DIR",
                   help="Where each source's images live, e.g. nga=data/raw/nga")
    p.add_argument("--output", type=Path, default=Path("data/damaged"))
    p.add_argument("--recipe", default="medium", choices=sorted(RECIPES))
    p.add_argument("--recipes", default="",
                   help="Comma-separated recipes to sample from per patch, e.g. light,medium,heavy. "
                        "Overrides --recipe. Each patch records the one it drew, so evaluation can "
                        "group by severity instead of assuming a single damage level.")
    p.add_argument("--splits", default=",".join(SPLITS),
                   help="Comma-separated subset of train,val,test")
    p.add_argument("--patches-per-image", type=int, default=4)
    p.add_argument("--crop-size", type=int, default=256)
    p.add_argument("--mask-scope", default="localized", choices=["applied", "localized"],
                   help="localized masks cover only the drawn damage, not the global effects")
    p.add_argument("--hflip", action="store_true", help="Also mirror patches at random")
    p.add_argument("--limit", type=int, default=0, help="Use at most this many clean images (0 = all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--format", default="png", choices=["png", "jpg"],
                   help="png keeps the damage lossless; jpg is ~8x smaller")
    p.add_argument("--force", action="store_true", help="Rewrite patches that already exist")
    p.add_argument("--dry-run", action="store_true", help="Report what would be written")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if any(s not in SPLITS for s in splits) or not splits:
        print(f"--splits must be a subset of {','.join(SPLITS)}", file=sys.stderr)
        return 2
    if args.patches_per_image < 1 or args.crop_size < 1:
        print("--patches-per-image and --crop-size must be positive", file=sys.stderr)
        return 2

    try:
        roots = parse_roots(args.roots)
        rows = [r for r in _load_manifest(args.manifest, None)
                if r["kind"] == "clean" and r.get("split", "train") in splits]
    except (OSError, ValueError, KeyError) as exc:
        print(f"Cannot read the inputs: {exc}", file=sys.stderr)
        return 1
    missing = sorted({r["source"] for r in rows} - set(roots))
    if missing:
        print(f"No --roots entry for: {', '.join(missing)}", file=sys.stderr)
        return 2
    if not rows:
        print(f"No clean images in {args.manifest} for splits {','.join(splits)}", file=sys.stderr)
        return 1
    # Deterministic order that is not grouped by split, so --limit still
    # samples from train, val and test.
    rows.sort(key=lambda r: (r["source"], r["path"]))
    if args.limit:
        rows = rows[:args.limit]

    output = args.output.expanduser().resolve()
    suffix = f".{args.format}"
    encoding = {"format": "JPEG", "quality": 95} if args.format == "jpg" else {"format": "PNG"}
    if args.recipes:
        recipe_pool = [r.strip() for r in args.recipes.split(",") if r.strip()]
        unknown = sorted(set(recipe_pool) - set(RECIPES))
        if unknown:
            raise SystemExit(f"Unknown recipe(s) {unknown}. Available: {sorted(RECIPES)}")
    else:
        recipe_pool = [args.recipe]
    print(f"{len(rows)} clean images x {args.patches_per_image} patches = "
          f"{len(rows) * args.patches_per_image} triplets at {args.crop_size}px, "
          f"recipe{'s' if len(recipe_pool) > 1 else ''} "
          f"{', '.join(repr(r) for r in recipe_pool)}")
    if args.dry_run:
        return 0

    records: list[dict[str, str]] = []
    severity_totals: dict[str, float] = {}
    coverage: list[float] = []
    written = skipped = failed = 0
    for index, row in enumerate(rows, start=1):
        try:
            source_image = _image(roots[row["source"]] / row["path"])
        except (OSError, ValueError, KeyError) as exc:
            failed += 1
            print(f"  Skipping {row['source']}/{row['path']}: {exc}", file=sys.stderr)
            continue
        for patch_index in range(args.patches_per_image):
            rng = patch_rng(row, patch_index, args.seed)
            recipe = rng.choice(recipe_pool)
            effects = resolve_severities(recipe, rng)
            key = patch_key(row, patch_index)
            relatives = {kind: f"{kind}/{row['split']}/{key}{suffix}"
                         for kind in ("clean", "damaged", "mask")}
            paths = {kind: output / rel for kind, rel in relatives.items()}
            for severity_effect, severity in effects:
                severity_totals[severity_effect.__name__] = (
                    severity_totals.get(severity_effect.__name__, 0.0) + severity)
            records.append({
                "split": row["split"], "source": "synthetic", "kind": "paired",
                "painting_id": row["painting_id"], "image_id": f"{row['image_id']}#p{patch_index}",
                "path": relatives["damaged"], "target_path": relatives["clean"],
                "mask_path": relatives["mask"], "clean_source": row["source"],
                "clean_path_in_source": row["path"], "patch_index": str(patch_index),
                "recipe": recipe,
                "severities": ";".join(f"{e.__name__}={s}" for e, s in effects),
                "crop_size": str(args.crop_size), "seed": str(args.seed),
            })
            if not args.force and all(p.is_file() for p in paths.values()):
                skipped += 1
                continue
            (clean,) = _aligned_crop([source_image], crop_size=args.crop_size,
                                     training=True, hflip=args.hflip, rng=rng)
            sequence = DamageSequence(effects, return_mask=True, mask_scope=args.mask_scope)
            damaged, mask = cast(tuple[Image.Image, Image.Image], sequence(clean.copy(), rng))
            coverage.append(float(np.asarray(mask, dtype=np.float32).mean()) / 255)
            for kind, image in (("clean", clean), ("damaged", damaged), ("mask", mask)):
                paths[kind].parent.mkdir(parents=True, exist_ok=True)
                temporary = paths[kind].with_name(paths[kind].name + ".part")
                image.save(temporary, **encoding)
                temporary.replace(paths[kind])
            written += 1
        if index % 50 == 0:
            print(f"  {index}/{len(rows)} images ({written} patches written, {skipped} already present)",
                  flush=True)

    if not records:
        print("Nothing to write; every source image failed to load.", file=sys.stderr)
        return 1
    write_csv(output / "manifest.csv", records, FIELDS)
    summary = {
        "recipe": recipe_pool[0] if len(recipe_pool) == 1 else None,
        "recipes": recipe_pool,
        "effects": sorted({e.__name__ for r in recipe_pool for e, _ in RECIPES[r]}),
        "mean_severity": {name: round(total / len(records), 4)
                          for name, total in sorted(severity_totals.items())},
        "crop_size": args.crop_size, "patches_per_image": args.patches_per_image,
        "seed": args.seed, "format": args.format, "mask_scope": args.mask_scope,
        "hflip": args.hflip, "source_images": len(rows), "triplets": len(records),
        "patches_written": written, "patches_already_present": skipped,
        "source_images_failed": failed,
        "patches_per_split": {s: sum(r["split"] == s for r in records) for s in splits},
        "mean_mask_coverage": round(sum(coverage) / len(coverage), 4) if coverage else None,
        "note": "Synthetic pairs. kind=paired means spatially aligned, not a verified "
                "restoration pair; regenerate with the same --seed instead of copying.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {written} new triplets to {output} ({skipped} already present)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
