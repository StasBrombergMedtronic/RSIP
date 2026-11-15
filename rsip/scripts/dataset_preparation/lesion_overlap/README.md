# Lesion overlap generation

This package implements the workflow exposed by
`generate_lesion_overlap_nrrds.py`. The original script remains the compatible
import path and executable entrypoint. It re-exports the historical API while
the focused modules here own the implementation.

## Module map

- `dependencies.py` imports the imaging libraries used by the package.
- `definitions.py` contains constants and the immutable records exchanged between
  processing stages.
- `slicer_nrrd.py` parses Slicer metadata, decodes layered labelmaps, constructs
  output segment metadata, and performs the final NRRD write.
- `geometry.py` interprets NRRD geometry and places a cropped segmentation on a
  CT NIfTI grid.
- `filtering.py` measures connected components in millimetres and implements
  overlap-output and standalone Slicer-NRRD filtering.
- `overlap.py` performs voting, provenance resolution, filtering orchestration,
  consensus-prioritized capping, and final output construction.
- `google_workflow.py` contains CSV, Drive, and review-sheet integration.
- `pipeline.py` discovers cases and coordinates local generation and optional
  publication.

## Normal generation flow

`build_overlap_segmentation()` performs the following ordered flow entirely in
memory and writes only the final result.

1. **Read each annotator once.** `_load_seg_nrrd()` returns the decoded 3D
   labelmap, its label-to-name map, and the original header from one NRRD read.
   The first non-empty input header becomes the geometry source. If every input
   is empty, the best reference geometry encoded in the empty headers is used.
2. **Normalize Slicer labelmaps.** A regular 3D labelmap is remapped to unique
   positive labels. A layered 4D labelmap is moved internally to
   `(x, y, z, layer)` and its segments are merged into one unique 3D labelmap.
   Duplicate label values are supported when metadata distinguishes segments;
   actual voxel overlap between segments in one annotator is rejected.
3. **Build the vote map.** Each non-empty annotator contributes one binary vote
   per voxel. Connected components are found over the union of all votes using
   the requested 6-, 18-, or 26-neighbour connectivity.
4. **Choose voxels for each overlap component.** A component whose maximum vote
   is one keeps its single-annotator voxels. A maximum of two requires both
   votes. A maximum of three or more requires at least two votes. This is the
   historical `_required_votes_for_component()` rule.
5. **Resolve provenance.** For each retained connected region, every annotator
   crop is inspected once. The segment name is retained only when all
   contributing names agree after lower-casing; otherwise it is `NA`.
   Contributing annotators are recorded in input order with duplicates removed.
   Segment color represents the component's maximum overlap count.
6. **Filter by physical component size.** Filtering runs on the complete,
   uncapped overlap result. Components are measured from their axis-aligned
   voxel bounds and the NRRD spatial step matrix:
   - major axis must be at least 3 mm;
   - minor axis must be at least 2 mm, unless volume is greater than 10 mm3;
   - connectivity defaults to 26.

   Removed components are not discarded. Each becomes an independent
   `not a nodule (filtered <3mm)` segment. A retained lesion with major axis in
   `[3, 5)` mm receives the ` (>=3,<5mm)` suffix once.
7. **Apply the final cap after filtering.** Only retained lesion segments
   (`overlap_count > 0`) count toward the threshold. When more than 15 remain,
   exactly five lesions are selected:
   - full consensus means `overlap_count == number of annotator files`;
   - full-consensus lesions rank first by descending voxel volume;
   - remaining slots are filled by lower-consensus lesions in descending
     volume;
   - equal-volume candidates preserve original segment order.

   Every excluded lesion remains in the output as
   `not a nodule (removed cap_threshold)`. Existing filtered placeholders do not
   consume one of the five lesion slots. Labels are then remapped densely while
   retaining segment order.
8. **Finalize Slicer metadata.** Duplicate display names receive stable numeric
   suffixes. The output header is rebuilt with sequential `SegmentN_*` entries,
   stable names, IDs, label values, colors, layers, and extents. Writer-visible
   names retain the historical numeric prefix such as `1_overlap3(...)`.
9. **Optionally align to CT.** CT shape and affine are loaded once. For a
   non-empty result, the NRRD and CT orientation/spacing matrices must match,
   the crop origin must map to integer CT voxel coordinates, and the crop must
   fit completely inside the CT grid. The data is returned unchanged when it is
   already aligned; otherwise it is padded with zeroes onto the CT grid.
10. **Write once.** The final header and labelmap are passed directly to
    `nrrd.write`, followed by mode `0775`. There is no unaligned temporary NRRD,
    reread, or second compression pass.

## Geometry and empty results

NRRD spatial directions and origin are interpreted in their declared RAS or LPS
space and converted to a RAS affine for comparison with NIfTI. CT-aligned output
preserves the input choice of RAS versus LPS, records the full CT reference
geometry, resets the reference extent offset, and shifts valid segment extents.
Missing or malformed extents are recomputed from the aligned labelmap.

An all-empty input commonly uses a `1 x 1 x 1` Slicer placeholder whose real
reference shape is stored in conversion parameters. Without a CT, output uses
that reference shape. With a CT, the placeholder geometry is deliberately not
validated as a crop: a CT-sized zero labelmap and empty extent are constructed
directly. This matches historical empty-output behavior.

`fix_seg_nrrd_to_ct_v2()` remains available for callers that need file-to-file
alignment. It reads the supplied segmentation once, delegates to the same
in-memory geometry primitive, and writes once.

## Legacy recovery flow

`build_overlap_segmentation_stages()` is retained for
`recover_removed_lesions_in_overlap_nrrds.py`. It returns both the uncapped
overlap and the historical volume-only stage cap so recovery can distinguish
regions removed by older generation behavior. Normal generation does not
materialize that unused capped volume.

The recovery utility and compatibility facade continue to use the same public
constants, dataclasses, functions, and repo-consumed private helpers.

## Batch and Google flow

`build_overlap_for_cases()` indexes the configured dataset roots, requires three
annotator `.seg.nrrd` files per case, locates a CT when present, skips existing
output unless overwrite is enabled, and reports per-run counters. Cases are
processed sequentially so messages and external side effects retain their
historical order.

When publication is enabled:

1. Drive and Sheets clients are authenticated.
2. The CSV snapshot already downloaded by `main()` is reused for both case
   selection and annotator lookup. An empty first response retains the old
   second-download fallback.
3. Successful Drive folder resolutions are cached only for that batch run.
   Shared dataset/batch folders and the uploaded case-folder ID are reused; no
   cache survives the process.
4. The overlap file is still found-before-create/update to prevent duplicates.
5. Existing and in-run duplicate review keys are skipped.
6. Review rows are inserted, populated, formatted, linked to their Drive case
   folders, and read back with retries. The read-back is intentional correctness
   verification, not a redundant round-trip.

Dry-run mode performs no Drive or Sheets writes and retains the existing preview
messages and optional read-only duplicate checks.

## Performance and compatibility invariants

- Annotator NRRDs are read once during normal generation.
- Connected-component arrays are limited to each segment's bounding crop;
  full-volume masks are not created per component.
- Component measurements and retained bounds are reused for filtering metadata.
- Cap candidates share one voxel-count scan, and label remapping is one indexed
  volume pass.
- CT geometry and crop offset are computed once, and final generation performs
  one NRRD write.
- Filtering always precedes the final consensus-prioritized cap.
- Decoded arrays, normalized headers, segment order, names, colors, extents,
  permissions, output paths, and external behavior are compatibility
  requirements. Compressed gzip bytes need not be identical.
- The custom parser must not be replaced with `rsip.src.utils.nrrd_io`: its
  metadata coercion, list-axis rules, and coordinate conversion differ for valid
  Slicer edge cases.

All validation occurs before the final output write. Geometry or processing
failures therefore leave no newly created output or temporary unaligned file.
