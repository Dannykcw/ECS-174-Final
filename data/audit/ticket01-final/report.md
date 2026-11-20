# Artwork audit

**Human approval: required.** No data or split repairs applied.

- Manifest rows: 883
- Referenced images: 883
- Readable images: 883
- Machine status: blocked
- Review candidates: 190
- Proposed review holds: 282

## Scope and limits

All readable manifest-referenced images are compared across sources using exact bytes,
declared IDs, before/after filename families and 64-bit grayscale dHash.
Visual distance threshold: 8 / 64 bits.
Similarity is a candidate signal, not identity proof. Crops, rotations, different
photographs and substantial edits can be missed. Unreferenced raw files are not scanned.
Quality sheets are bounded samples (seed 42, up to 8 per source), not automatic frame/watermark/non-painting detection.
Unresolved identity candidates must stay out of measured selections pending review.
Rights uncertainty is a warning for local coursework, not permission or redistribution clearance.
Source-level declarations do not verify rights to every artwork.
No aligned supervised pairs or training quality are certified by this report.

## Review artifacts

- [inventory](inventory.csv)
- [findings](findings.csv)
- [candidates](candidates.csv)
- [provenance](provenance.csv)
- [proposed_groups](proposed_groups.csv)
- [image_reviews](image_reviews.csv)
- [proposed_exclusions](proposed_exclusions.csv)
- [summary](summary.json)
- [candidate_sheets](candidates-001.jpg)
- [candidate_sheets](candidates-002.jpg)
- [candidate_sheets](candidates-003.jpg)
- [candidate_sheets](candidates-004.jpg)
- [candidate_sheets](candidates-005.jpg)
- [candidate_sheets](candidates-006.jpg)
- [candidate_sheets](candidates-007.jpg)
- [candidate_sheets](candidates-008.jpg)
- [candidate_sheets](candidates-009.jpg)
- [candidate_sheets](candidates-010.jpg)
- [candidate_sheets](candidates-011.jpg)
- [candidate_sheets](candidates-012.jpg)
- [candidate_sheets](candidates-013.jpg)
- [candidate_sheets](candidates-014.jpg)
- [candidate_sheets](candidates-015.jpg)
- [candidate_sheets](candidates-016.jpg)
- [candidate_sheets](candidates-017.jpg)
- [candidate_sheets](candidates-018.jpg)
- [candidate_sheets](candidates-019.jpg)
- [candidate_sheets](candidates-020.jpg)
- [candidate_sheets](candidates-021.jpg)
- [candidate_sheets](candidates-022.jpg)
- [candidate_sheets](candidates-023.jpg)
- [candidate_sheets](candidates-024.jpg)
- [quality_sheets](quality-001.jpg)
- [quality_sheets](quality-002.jpg)
- [report](report.md)

## Next action

Review contact sheets and findings. Record candidate outcomes as same_painting,
different_painting or unresolved. Request approval before applying group proposals
or exclusions, then rerun checks on the intended selection. This report does not
unblock evaluation or complete ticket 01 by itself.
