"""Read-only artwork audit used by notebooks; no downloads or split mutation.

The returned candidates and proposed exports require human review. Neither
visual similarity nor a successful machine check certifies restoration pairs,
usage rights, or a leakage-free experiment selection.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import textwrap
from itertools import combinations
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from scripts.split_data import DSU


@dataclass
class AuditResult:
    images: list[dict] = field(default_factory=list)
    findings: list[dict] = field(default_factory=list)
    candidates: list[dict] = field(default_factory=list)
    provenance: list[dict] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    roots: dict[str, Path] = field(default_factory=dict, repr=False)
    protected_dirs: list[Path] = field(default_factory=list, repr=False)


def _finding(result, code, source="", path="", detail="", severity="block"):
    result.findings.append(dict(code=code, source=source, path=path,
                                detail=detail, severity=severity))


def _record_provenance(result, source_terms, nga_objects_path):
    metadata = {}
    for source in sorted({i["source"] for i in result.images}):
        root = result.roots.get(source)
        manifest = root / "manifest.csv" if root else None
        if manifest and manifest.is_file():
            try:
                with manifest.open(newline="", encoding="utf-8-sig") as f:
                    for row in csv.DictReader(f):
                        metadata[(source, row.get("path", ""))] = row
            except (OSError, csv.Error) as exc:
                _finding(result, "metadata_unavailable", source, detail=str(exc), severity="warning")
    credits = {}
    if nga_objects_path is not None and any(i["source"] == "nga" for i in result.images):
        path = Path(nga_objects_path).expanduser().resolve()
        result.protected_dirs.append(path.parent)
        wanted = {m.get("object_id") for (s, _), m in metadata.items() if s == "nga"}
        try:
            with path.open(newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    key = row.get("objectid")
                    if key in wanted:
                        credits[key] = {k: row.get(k, "") for k in
                                        ("accessionnum", "creditline", "wikidataid", "attribution", "provenancetext")}
                        if wanted.issubset(credits):
                            break
        except (OSError, csv.Error) as exc:
            _finding(result, "metadata_unavailable", "nga", detail=str(exc), severity="warning")
    warned = set()
    for image in result.images:
        source, rel = image["source"], image["path"]
        meta, terms = metadata.get((source, rel), {}), source_terms.get(source, {})
        rights = meta.get("rights", "")
        declared = bool(rights or terms.get("declared_license"))
        result.provenance.append(dict(source=source, path=rel,
                                      object_id=meta.get("object_id", ""),
                                      artist=meta.get("artist", ""), title=meta.get("title", ""),
                                      rights=rights, rights_status="declared_only" if declared else "unknown",
                                      source_terms=dict(terms), download_metadata=dict(meta),
                                      **credits.get(meta.get("object_id"), {})))
        if not declared and source not in warned:
            warned.add(source)
            _finding(result, "rights_unknown", source, detail="No local rights declaration; local-course warning, not permission",
                     severity="warning")


def _family(path):
    stem = re.sub(r"(?i)(?:^|[-_ ])(?:before|after)(?=$|[-_ ])", " ", Path(path).stem)
    return re.sub(r"[^a-z0-9]", "", stem.lower())


def _screen_candidates(result, hash_distance):
    identity_splits = {}
    for image in result.images:
        for identity in image["painting_ids"]:
            if identity:
                identity_splits.setdefault(identity, set()).update(image["splits"])
        if {"clean", "damaged"}.issubset(image["kinds"]):
            _finding(result, "cross_label_duplicate", image["source"], image["path"],
                     "The same file is labeled both clean and damaged; review without relabeling")
    for identity, splits in sorted(identity_splits.items()):
        if len(splits) > 1:
            _finding(result, "declared_identity_leakage",
                     detail=f"{identity}: {', '.join(sorted(splits))}")
    readable = [i for i in result.images if i["status"] == "ok"]
    for a, b in combinations(readable, 2):
        distance = (int(a["visual_hash"], 16) ^ int(b["visual_hash"], 16)).bit_count()
        evidence = []
        if a["sha256"] == b["sha256"]:
            evidence.append("exact_bytes")
        if set(a["painting_ids"]) & set(b["painting_ids"]) - {""}:
            evidence.append("declared_identity")
        if _family(a["path"]) and _family(a["path"]) == _family(b["path"]):
            evidence.append("filename_family")
        if distance <= hash_distance:
            evidence.append("visual_similarity")
        if not evidence:
            continue
        keys = [[i["source"], i["path"], i["sha256"]] for i in (a, b)]
        conflict = (a["sha256"] == b["sha256"] and
                    {"clean", "damaged"}.issubset(set(a["kinds"]) | set(b["kinds"])))
        candidate = dict(candidate_id=hashlib.sha256(json.dumps(keys).encode()).hexdigest()[:16],
                         source_a=a["source"], path_a=a["path"],
                         source_b=b["source"], path_b=b["path"],
                         splits_a=a["splits"], splits_b=b["splits"],
                         evidence=evidence, hash_distance=distance,
                         cross_split=len(set(a["splits"]) | set(b["splits"])) > 1,
                         label_conflict=conflict, outcome="unresolved", note="")
        result.candidates.append(candidate)
        if "exact_bytes" in evidence and candidate["cross_split"]:
            for image in (a, b):
                _finding(result, "exact_byte_leakage", image["source"], image["path"],
                         f"Byte-identical images cross splits: {a['source']}:{a['path']} / {b['source']}:{b['path']}")
        if conflict:
            _finding(result, "cross_label_duplicate", a["source"], a["path"],
                     f"Identical bytes also occur at {b['source']}:{b['path']} with conflicting labels")


def audit_dataset(manifests: Mapping[str, str | Path], roots: Mapping[str, str | Path],
                  *, crop_size: int = 256, hash_distance: int = 8,
                  reviews=(), source_terms=None,
                  nga_objects_path: str | Path | None = None) -> AuditResult:
    """Inspect split CSVs and referenced images; input files are never changed.

    Invalid CSV schemas raise ValueError. Missing files, unsafe paths, invalid
    rows/pairs and decode errors are returned as blocking findings. Small images
    are review warnings, not automatic exclusions.
    """
    if crop_size < 1 or not 0 <= hash_distance <= 64:
        raise ValueError("crop_size must be positive; hash_distance must be between 0 and 64")
    result = AuditResult(roots={s.lower(): Path(p).expanduser().resolve() for s, p in roots.items()})
    result.protected_dirs = [*result.roots.values(),
                             *(Path(p).expanduser().resolve().parent for p in manifests.values())]
    records = []
    for split, manifest in sorted(manifests.items()):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown manifest split: {split}")
        if not Path(manifest).is_file():
            _finding(result, "missing_manifest", detail=f"{split}: {manifest}")
            continue
        with Path(manifest).open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = {"split", "source", "kind", "painting_id", "image_id", "path", "target_path"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{manifest}: expected manifest columns {sorted(required)}")
            for raw in reader:
                row = {k: (raw.get(k) or "").strip() for k in required}
                row["source"] = row["source"].lower()
                if row["split"] != split:
                    _finding(result, "split_mismatch", row["source"], row["path"],
                             f"Row declares {row['split']!r} inside {split} manifest")
                row["split"] = split
                if row["kind"] not in {"clean", "damaged", "paired"}:
                    _finding(result, "invalid_kind", row["source"], row["path"], row["kind"])
                if not row["painting_id"] or not row["image_id"]:
                    _finding(result, "missing_identity", row["source"], row["path"])
                if ((row["kind"] == "paired" and
                     (not row["target_path"] or row["path"] == row["target_path"])) or
                        (row["kind"] != "paired" and row["target_path"])):
                    _finding(result, "invalid_pair", row["source"], row["path"],
                             "Paired rows need a distinct target; other kinds must have no target")
                records.append(row)
    by_path = {}
    for row in records:
        entries = [(row["path"], "damaged" if row["kind"] == "paired" else row["kind"])]
        if row["target_path"]:
            entries.append((row["target_path"], "clean"))
        for rel, kind in entries:
            key = (row["source"], rel)
            if key not in by_path:
                by_path[key] = dict(source=row["source"], path=rel, splits=set(), kinds=set(), painting_ids=set())
            record = by_path[key]
            record["splits"].add(row["split"])
            record["kinds"].add(kind)
            record["painting_ids"].add(row["painting_id"])
    for (source, rel), record in sorted(by_path.items()):
        record.update(status="ok", width=0, height=0, sha256="")
        root, relative = result.roots.get(source), Path(rel)
        if root is None:
            record["status"] = "missing_root"
            _finding(result, "missing_root", source, rel)
        elif (not rel or relative.is_absolute() or ".." in relative.parts
              or not (root / relative).resolve().is_relative_to(root)):
            record["status"] = "unsafe_path"
            _finding(result, "unsafe_path", source, rel, "Expected a source-relative path contained in its root")
        else:
            path = root / relative
            if not path.is_file():
                record["status"] = "missing_file"
                _finding(result, "missing_file", source, rel, "Referenced image does not exist")
            else:
                try:
                    record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                    with Image.open(path) as image:
                        image.load()
                        record["width"], record["height"] = image.size
                        pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
                        bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
                        record["visual_hash"] = f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"
                    if min(record["width"], record["height"]) < crop_size:
                        _finding(result, "small_image", source, rel,
                                 f"{record['width']}x{record['height']} below patch size {crop_size}; review only",
                                 severity="warning")
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    record["status"] = "unreadable_image"
                    _finding(result, "unreadable_image", source, rel, str(exc))
        for key in ("splits", "kinds", "painting_ids"):
            record[key] = sorted(record[key])
        result.images.append(record)
    for row in records:
        if row["kind"] != "paired" or not row["target_path"]:
            continue
        a = by_path[(row["source"], row["path"])]
        b = by_path[(row["source"], row["target_path"])]
        if a["status"] == b["status"] == "ok" and (a["width"], a["height"]) != (b["width"], b["height"]):
            _finding(result, "pair_size_mismatch", row["source"], row["path"],
                     f"Target {row['target_path']}: dimensions differ; alignment not established")
        _finding(result, "pair_alignment_unverified", row["source"], row["path"],
                 f"Target {row['target_path']}: size/filename checks do not verify spatial alignment",
                 severity="review")
    _record_provenance(result, source_terms or {}, nga_objects_path)
    _screen_candidates(result, hash_distance)
    by_id = {c["candidate_id"]: c for c in result.candidates}
    reviewed = set()
    for review in reviews:
        key, outcome = review.get("candidate_id"), review.get("outcome")
        if key not in by_id or key in reviewed or outcome not in {"unresolved", "same_painting", "different_painting"}:
            raise ValueError(f"Invalid, duplicate or non-current candidate review: {key}")
        reviewed.add(key)
        by_id[key].update(outcome=outcome, note=review.get("note", ""))
    confirmed = DSU()
    for candidate in result.candidates:
        if candidate["outcome"] == "same_painting":
            confirmed.union(*(json.dumps([candidate[f"source_{s}"], candidate[f"path_{s}"]]) for s in ("a", "b")))
    for candidate in result.candidates:
        if (candidate["outcome"] == "different_painting" and
                confirmed.find(json.dumps([candidate["source_a"], candidate["path_a"]])) ==
                confirmed.find(json.dumps([candidate["source_b"], candidate["path_b"]]))):
            raise ValueError(f"Contradictory identity review: {candidate['candidate_id']}")
    result.summary = dict(records=len(records), images=len(result.images),
                          readable_images=sum(i["status"] == "ok" for i in result.images),
                          rows_by_split=dict(Counter(r["split"] for r in records)),
                          rows_by_source_kind=dict(Counter(f"{r['source']}:{r['kind']}" for r in records)),
                          screened_pairs=sum(i["status"] == "ok" for i in result.images) *
                          (sum(i["status"] == "ok" for i in result.images) - 1) // 2,
                          candidates=len(result.candidates), hash_distance=hash_distance,
                          visual_method="64-bit grayscale dHash; candidate screening only",
                          human_approved=False,
                          machine_status="blocked" if any(f["severity"] == "block" for f in result.findings) else "review_required")
    return result


def _write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list))
                             else v for k, v in row.items()})


def _contact_sheets(result, output, name, pairs):
    paths = []
    for page_start in range(0, len(pairs), 8):
        page = pairs[page_start:page_start + 8]
        sheet = Image.new("RGB", (760, 260 * len(page)), "white")
        draw = ImageDraw.Draw(sheet)
        for row, (caption, images) in enumerate(page):
            draw.text((8, row * 260 + 4), caption, fill="black")
            for col, image in enumerate(images):
                x, y = col * 380 + 8, row * 260 + 25
                label = f"{image['source']}:{image['path']}"
                draw.text((x, y), "\n".join(textwrap.wrap(label, 48)[:2]), fill="black")
                try:
                    root = result.roots.get(image["source"])
                    path = root / image["path"] if root else None
                    if (image["status"] != "ok" or path is None or
                            not path.resolve().is_relative_to(root)):
                        raise ValueError("Unsafe or unavailable image; see inventory")
                    with Image.open(path) as opened:
                        preview = ImageOps.exif_transpose(opened).convert("RGB")
                        preview.thumbnail((360, 190))
                    sheet.paste(preview, (x, y + 35))
                except (OSError, ValueError, Image.DecompressionBombError):
                    draw.text((x, y + 50), "Image unavailable; see inventory", fill="red")
        path = output / f"{name}-{len(paths) + 1:03d}.jpg"
        sheet.save(path, quality=85)
        paths.append(path)
    return paths


def export_audit(result: AuditResult, output_dir: str | Path, *, image_reviews=()) -> dict:
    """Write a new review directory, never source data or split assignments.

    The directory must be empty. Exclusions are proposals only, not a usable
    filtered dataset. Choose a fresh output directory for each notebook run.
    """
    image_reviews = [dict(r) for r in image_reviews]
    known = {(i["source"], i["path"]) for i in result.images}
    seen = set()
    for review in image_reviews:
        key = review.get("source"), review.get("path")
        if key not in known or key in seen or review.get("outcome") not in {"keep", "propose_exclude", "unresolved"}:
            raise ValueError(f"Invalid, duplicate or non-current image review: {key}")
        seen.add(key)
    output = Path(output_dir).expanduser().resolve()
    for protected in result.protected_dirs:
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError(f"Audit output overlaps protected input directory: {protected}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Choose a new/empty audit output directory; existing reports are not overwritten")
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    groups = DSU()
    members = {}
    for candidate in result.candidates:
        if candidate["outcome"] == "same_painting":
            keys = []
            for suffix in ("a", "b"):
                source, path = candidate[f"source_{suffix}"], candidate[f"path_{suffix}"]
                key = json.dumps([source, path])
                keys.append(key)
                members[key] = (source, path)
            groups.union(*keys)
    proposals = [dict(source=source, path=path,
                      painting_id="audit-" + hashlib.sha256(groups.find(key).encode()).hexdigest()[:16])
                 for key, (source, path) in sorted(members.items())]
    tables = {
        "inventory": (result.images, ["source", "path", "splits", "kinds", "painting_ids",
                                      "status", "width", "height", "sha256", "visual_hash"]),
        "findings": (result.findings, ["code", "severity", "source", "path", "detail"]),
        "candidates": (result.candidates, ["candidate_id", "source_a", "path_a", "source_b", "path_b",
                                         "splits_a", "splits_b", "evidence", "hash_distance", "cross_split",
                                         "label_conflict", "outcome", "note"]),
        "provenance": (result.provenance, ["source", "path", "object_id", "artist", "title",
                                         "rights", "rights_status", "source_terms", "download_metadata",
                                         "accessionnum", "creditline", "wikidataid", "attribution", "provenancetext"]),
        "proposed_groups": (proposals, ["source", "path", "painting_id"]),
        "image_reviews": (image_reviews, ["source", "path", "concern", "outcome", "note"]),
    }
    held = {}
    for candidate in result.candidates:
        if (candidate["outcome"] == "unresolved" or candidate["label_conflict"] or
                (candidate["outcome"] == "same_painting" and candidate["cross_split"])):
            for suffix in ("a", "b"):
                key = candidate[f"source_{suffix}"], candidate[f"path_{suffix}"]
                held.setdefault(key, set()).add(candidate["candidate_id"])
    for review in image_reviews:
        if review["outcome"] != "keep":
            held.setdefault((review["source"], review["path"]), set()).add(
                "Image review: " + review.get("concern", "unspecified concern"))
    for finding in result.findings:
        if finding["severity"] == "block" and (finding["source"], finding["path"]) in known:
            held.setdefault((finding["source"], finding["path"]), set()).add(finding["code"])
    identity_splits = {}
    for image in result.images:
        for identity in image["painting_ids"]:
            identity_splits.setdefault(identity, set()).update(image["splits"])
    for image in result.images:
        if any(len(identity_splits[i]) > 1 for i in image["painting_ids"]):
            held.setdefault((image["source"], image["path"]), set()).add("declared_identity_leakage")
    exclusions = [dict(source=s, path=p, reason="Review hold: " + ", ".join(sorted(ids)))
                  for (s, p), ids in sorted(held.items())]
    tables["proposed_exclusions"] = (exclusions, ["source", "path", "reason"])
    for name, (rows, fields) in tables.items():
        files[name] = output / f"{name}.csv"
        _write_csv(files[name], rows, fields)
    files["summary"] = output / "summary.json"
    files["summary"].write_text(json.dumps(result.summary, indent=2) + "\n", encoding="utf-8")
    lookup = {(i["source"], i["path"]): i for i in result.images}
    pairs = [(f"{c['candidate_id']} | {c['outcome']} | {', '.join(c['evidence'])}",
              [lookup[(c["source_a"], c["path_a"])], lookup[(c["source_b"], c["path_b"])]])
             for c in result.candidates]
    files["candidate_sheets"] = _contact_sheets(result, output, "candidates", pairs)
    quality = []
    for source in sorted(result.roots):
        pool = [i for i in result.images if i["source"] == source]
        sample = random.Random(42).sample(pool, min(8, len(pool)))
        for idx in range(0, len(sample), 2):
            quality.append((f"Quality review sample: {source}; inspect frames/watermarks/non-paintings",
                            sample[idx:idx + 2]))
    files["quality_sheets"] = _contact_sheets(result, output, "quality", quality)
    files["report"] = output / "report.md"
    lines = ["# Artwork audit", "", "**Human approval: required.** No data or split repairs applied.",
             "", f"- Manifest rows: {result.summary['records']}",
             f"- Referenced images: {result.summary['images']}",
             f"- Readable images: {result.summary['readable_images']}",
             f"- Machine status: {result.summary['machine_status']}",
             f"- Review candidates: {len(result.candidates)}",
             f"- Proposed review holds: {len(exclusions)}", "",
             "## Scope and limits", "",
             "All readable manifest-referenced images are compared across sources using exact bytes,",
             "declared IDs, before/after filename families and 64-bit grayscale dHash.",
             f"Visual distance threshold: {result.summary['hash_distance']} / 64 bits.",
             "Similarity is a candidate signal, not identity proof. Crops, rotations, different",
             "photographs and substantial edits can be missed. Unreferenced raw files are not scanned.",
             "Quality sheets are bounded samples (seed 42, up to 8 per source), not automatic frame/watermark/non-painting detection.",
             "Unresolved identity candidates must stay out of measured selections pending review.",
             "Rights uncertainty is a warning for local coursework, not permission or redistribution clearance.",
             "Source-level declarations do not verify rights to every artwork.",
             "No aligned supervised pairs or training quality are certified by this report.", "",
             "## Review artifacts", ""]
    for name, path in files.items():
        if isinstance(path, Path):
            lines.append(f"- [{name}]({path.name})")
        else:
            lines.extend(f"- [{name}]({p.name})" for p in path)
    lines += ["", "## Next action", "",
              "Review contact sheets and findings. Record candidate outcomes as same_painting,",
              "different_painting or unresolved. Request approval before applying group proposals",
              "or exclusions, then rerun checks on the intended selection. This report does not",
              "unblock evaluation or complete ticket 01 by itself."]
    files["report"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    return files
