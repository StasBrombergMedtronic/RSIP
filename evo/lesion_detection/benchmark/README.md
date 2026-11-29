# Lesion review-label filter (`lesion_mask_filter.py`)

Applies the Slicer review labels `maybe` and `not a nodule` (a per-case `.seg.nrrd`) to the ground-truth
lesion volume (legacy VTK `STRUCTURED_POINTS`).

The unified benchmark uses it automatically: with `include_maybe` / `include_not_a_nodule` set to `false` in
[run_benchmarks_cfg.json](../../benchmarks/run_benchmarks_cfg.json), GT lesions **fully** covered by a dropped label are
removed, together with their Dice-matched prediction. Filtering needs the case's review NRRD: if it is missing or
unreadable, the case fails instead of being evaluated unfiltered. The CLI below is for inspecting or pre-filtering GT
volumes by hand.

The standalone lesion benchmark defaults to filtering both labels; it also accepts these flags in a custom
[lesion evaluation config](lesion_det_eval_cfg.json).

The NRRD masks are aligned to the GT volume automatically (best axis order / flip against the GT lesions).

## Commands

Run from `v2/src/python`:

```powershell
# Per-lesion report for one case: size, overlap with each review mask, outcome, centroid
python -m evo.lesion_detection.benchmark.lesion_mask_filter report `
    /path/to/case/correctedGT/correctred_annotation.vtk /path/to/case/Lesions/lesions_overlap.seg.nrrd `
    --case 720 --per-lesion-csv /path/to/output/720_lesions.csv

# Zero the GT voxels covered by the selected masks and write a new VTK
python -m evo.lesion_detection.benchmark.lesion_mask_filter filter `
    /path/to/gt.vtk /path/to/lesions_overlap.seg.nrrd /path/to/gt.filtered.vtk --drop maybe

# Filter every case under a GT root and write a per-case CSV report
python -m evo.lesion_detection.benchmark.lesion_mask_filter batch `
    --gt-root /path/to/gt_root --nrrd-root /path/to/nrrd_root --cases auto --drop maybe,not_a_nodule
```

| Option | Commands | Description |
|---|---|---|
| `--drop` | `filter`, `batch` | Masks to drop: `maybe`, `not_a_nodule`, or both (default) |
| `--case` | `report` | Case id written into the report rows |
| `--per-lesion-csv` | `report` | Optional CSV with one row per lesion |
| `--cases` | `batch` | Comma list of case ids, or `auto` for every numeric folder under `--gt-root` |
| `--out-suffix` | `batch` | Output file suffix (default `.filtered.vtk`) |
| `--overwrite` | `batch` | Replace existing outputs |
| `--report` | `batch` | Report CSV path (default `<gt-root>/filter_report.csv`) |

Batch layout: `<gt-root>/<case>/correctred_annotation.vtk` and `<nrrd-root>/<case>/Lesions/lesions_overlap.seg.nrrd`.

## Outcomes

Each GT lesion is classified by how the review masks cover it:

| Outcome | Meaning |
|---|---|
| `kept` | Not covered by any review mask |
| `removed_<label>` | Fully covered (`maybe`, `not_a_nodule`, or `mixed` = both together) |
| `partial_<label>` | Partly covered; never dropped |
