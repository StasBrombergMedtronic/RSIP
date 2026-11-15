Dataset Preparation Pipeline (DICOM -> NIfTI + metadata)
========================================================

This folder contains the end-to-end pipeline for preparing CT datasets.
The flow is:

1) Extract DICOMs if needed (tar archives)
2) Find valid series per case
3) Pick the best series per case
4) Aggregate metadata spreadsheets
5) Enrich / filter metadata
6) Convert to NIfTI (CT.nii.gz)
7) (Optional) Create initial segmentations
8) Save per-case metadata files
9) Generate ctvolume files

Each step is a self-contained script, but the recommended flow below keeps
outputs consistent between steps.


Expected DICOM Layout
---------------------
The filtering code supports either layout:

<raw_root>/
<raw_root>/<dataset_name>/dicomweb/studies/<study_uid>/series/<series_uid>/instances/
<raw_root>/<dataset_name>/<study_uid>/<series_uid>/

Notes:
- DICOM files may be ".dcm" or extensionless.
- Series DICOM files may be directly inside <series_uid> or inside an
  "instances" child folder.
- Series paths can be absolute paths or series UIDs; both are handled.


Inputs and Outputs
------------------
Inputs:
- Raw DICOM directory (see layout above)
- Metadata spreadsheets (.xlsx / .csv) in one folder. Partial tables are allowed;
  available state, imputed_ethnicity, imputed_race, patient_sex, parsed_patient_age,
  manufacturer, slices, and series_description fields are retained. Study IDs
  can use study_instance_uid, study_uid, case_id, or study_id; row_id/accession
  mappings can supply missing study IDs as described below.
- Optional ZIP columns, including `deid_zip_code`; leading zeroes survive and
  unambiguous values are written to each case as `first_3_digits_zip_code`.
- Optional manual best-series overrides (case_id -> series_id)
- Optional filtering rules (exclude_categories + exclude_mode)

Where inputs come from:
- Raw DICOMs come from the acquisition export. If they are in .tar files,
  extract them so each series contains DICOM files directly or through an
  "instances" folder.
- Metadata spreadsheets come from the site-provided Excel/CSV files.
  Place them in a single directory and run aggregation.
- Manual overrides are a small JSON/dict you create when automatic selection
  still leaves ties.

Key outputs:
- valid_series_mapping.json: case -> list of valid series folders
- valid_series_mapping_failure_report.json: invalid cases -> per-series failure reasons
- best_series_mapping.json: case -> chosen series (usually one)
- best_series_mapping_filtered.json: filtered mapping after metadata rules
- all_metadata_by_case.json: shared metadata artifact in the metadata folder
- CT.nii.gz: per-case NIfTI in output dataset folders
- case_metadata.json: per-case metadata file
- dicom_metadata.txt: per-case DICOM header dump


Step-by-Step Flow (with scripts)
--------------------------------

Step 0 (optional): Extract tar archives
Script: filter_raw_dicoms.py
Function: extract_tars_in_all_subfolders(...)

Step 1: Find valid series per case
Script: filter_raw_dicoms.py
Function: map_studies_to_valid_series(...)
Purpose: Filters out non-axial / non-contiguous / contrast series, enforces
         512x512 square slices, min slice count, and spacing thresholds.
Input required:
- Raw DICOM root directory (dataset root)
Output:
- case -> list of valid series paths (JSON)
- invalid cases -> per-series failure reasons (JSON sidecar)

Step 2: Choose the best series per case
Script: filter_raw_dicoms.py
Function: select_best_series_by_criteria(...)
Notes:
- Criteria are applied in order. Default order is:
  voxels, lung_kernel, kernel, lung_description, spacing, image_type, identical_hu
- lung_kernel prefers an exact LUNG ConvolutionKernel value, ignoring case and
  surrounding whitespace (including multivalued tags). All matching series are
  retained; if none match, all candidates continue to the next criterion.
- kernel continues to prefer the highest numeric kernel value.
- You can override per-case with manual_best_series.
Input required:
- valid series mapping JSON from Step 1
- optional manual_best_series dict
Output:
- case -> chosen series mapping (JSON)

Tier CSV (created by the main script after Step 2):
- <mapping_stem>_tiers.csv contains one sorted row per selected series, with
  case_id, chosen_series_id, tier_rank, low_reasons, medium_reasons,
  unverified_reasons, state, and zipcode columns. Tied series repeat geography.
- The script supplies metadata_folder even when train/test filtering is disabled.
  Shared metadata collation refreshes all_metadata_by_case.json and matches case
  IDs; states use normalized abbreviations and ZIPs use three-digit prefixes,
  preserving leading zeroes. Missing or conflicting fields are blank.
- Direct select_best_series_by_criteria(...) calls do not create a tier CSV.
  Call write_series_tier_csv(..., metadata_folder=...) explicitly to export it.
  Without metadata_folder, state and zipcode columns are present but blank.

Patient deduplication (part of Step 2, enabled by default):
- After best-series selection, keep one study per normalized PatientID across
  the supplied mapping. Matching trims whitespace and ignores case.
- Compare acquisition tiers only for patients with multiple selected studies:
  High > Medium > Low > Not evaluated. A study uses the highest tier among its
  selected series; equal-tier studies are resolved by lexicographic study UID.
- Preserve all selected series of the winning study. Excluded study keys remain
  present with empty lists. Studies with missing/unreadable/blank PatientIDs or
  conflicting IDs across selected series are excluded and reported.
- PatientID comes from each selected series' first readable DICOM header in
  sorted file order. Identity lookups are cached by path within the call.
- This stage also runs with criteria=[] and after manual overrides. It precedes
  minimum-tier and geography filtering; later exclusions do not restore another
  study for the patient. map_studies_to_valid_series still returns all valid studies.
- Tier evaluation reads headers without pixel data and runs only on selected
  series of duplicate patients. Its per-run cache is shared with minimum-tier
  filtering; pass tier_evaluation_cache to reuse those results for tier CSVs.
- Saving a mapping also writes <output_stem>_patient_dedup_report.json with
  summary counts, per-study decisions, PatientIDs, compared tiers, and winner
  study UIDs. This report describes this stage before later filters.
- Deduplication is scoped to one selection call, including merged raw roots;
  independent calls do not share patient state.

Optional minimum acquisition tier (part of Step 2):
- Pass minimal_tier="High", "Medium", "Low", or "Not evaluated" to
  select_best_series_by_criteria(...), or set minimal_tier in the script's
  configuration block. Names are case-insensitive and surrounding whitespace
  is ignored. None (the default) disables this stage and adds no tier evaluation.
- Ranking: High > Medium > Low > Not evaluated. For example, "Medium" retains
  High and Medium; "Low" also retains Low; "Not evaluated" retains all four.
  This uses the existing acquisition-tier evaluator and its existing rules.
- Series tiers come from DICOM acquisition checks in raw_dicom_tiers.py:
  evaluate_series_details evaluates the attributes, and _summarize combines
  them. Any Low check makes the series Low. Otherwise an unverified check
  makes it Not evaluated, then any Medium check makes it Medium; all remaining
  checks pass as High. A known Low finding takes precedence over missing data.
  This evidence precedence is separate from the acceptance ranking above.
  low_reasons, medium_reasons, and unverified_reasons describe those checks;
  a populated reason column does not by itself mean the series was excluded.
- Filter after best-series selection, including manual overrides and an empty
  criteria list, and before geography filtering or its assignment prompts.
  Remove individual below-threshold series from ties; retain a case if at least
  one chosen series passes. Excluded case keys remain present with empty lists.
  Do not select replacement candidates after this filter.
- When output_json_path is provided, save <output_stem>_tier_filter_report.csv
  beside the final mapping. Each selected series gets a row with the case ID,
  case decision/explanation, minimum tier, input/output counts, series ID/path,
  evaluated tier, series decision/explanation, and low/medium/unverified reasons.
  A case without selected series still gets a row with blank series fields.
  Case context repeats for tied series, including cases with mixed decisions.
  Summary counts continue to print to the terminal.
  These decisions describe the tier stage before later geography filtering.
  The final mapping and tier CSV include only series surviving all filters.
- Example: at minimal_tier="Medium", a case with High and Low selected series
  is kept with only its High series. Its tier report has two rows: the same
  kept case decision on both, but one kept and one excluded series decision.
  With minimal_tier="Not evaluated", even a series with unverified data passes
  this threshold; None disables the filter altogether.

Optional train/test geography filter (part of Step 2):
- Pass dataset_split="train" or "test", metadata_folder=<metadata directory>,
  and optionally test_set_zips_path / train_set_zips_path to
  select_best_series_by_criteria(...). dataset_split=None disables this stage.
- Both rule CSVs use site,zipcode,state columns, allowing blank cells. They
  default to test_set_zips.csv and train_set_zips.csv under
  /NAS/Medical/Lungs/Medtronic/lung_seg/test_set_limitations.
  Train-list matches are forbidden for test; test-list matches are forbidden for
  train. Each populated field is a rule at its level, even on a row with several
  populated fields. ZIP 301 is in test only; NC is a standalone train state rule.
- When running filter_raw_dicoms.py directly, set dataset_split and
  metadata_folder in its configuration block above __main__. Interactive rule
  prompting is enabled there when geography filtering is enabled.
- CSV files and every XLSX sheet directly in the folder are read during metadata
  collation. The geography filter collates once at initialization; a subsequent
  tier CSV export with metadata_folder performs its own refresh. CSVs support
  UTF-8 and Windows-1252. Table encodings are available in the in-memory
  collation diagnostics; the case CSV report contains decisions and provenance.
  Study ID aliases: case_id, study_uid, study_instance_uid, study_id.
  Records without study IDs join through row_id, then unambiguous
  accession_number mappings. Patient IDs alone are not used for joining studies.
  Excel identifier wrappers such as ="123.456" and surrounding quotes are removed.
- ZIPs are compared as three-digit prefixes; leading zeroes are preserved.
  US state names and abbreviations are normalized: North Carolina, NORTH
  CAROLINA, and NC all match the NC rule. Case metadata exports include state.
- Cases without a valid ZIP are excluded first, even with a known site/state.
  Then check matching site rules across both CSVs, followed by ZIP rules, then
  state rules. Only the first matching level decides. A site match overrides
  ZIP/state matches; an unmatched site can fall back to ZIP and then state.
  Shared ZIPs can be resolved by a matching site. If both CSVs match at the
  highest matching level, exclude the case from both splits and report the
  conflicting rules; a lower level cannot break the tie. Missing mappings and
  classification-relevant metadata conflicts also exclude both splits.
- At each level, conflicting candidate values are checked before its rules.
  For example, two sites block classification before ZIP rules can be tried.
  A single site matching a test rule decides immediately, however, so later
  ZIP/state conflicts do not override it (at least one usable ZIP and no identity
  conflicts are still required). The report lists all recorded metadata issues
  in conflict_details, including issues below the deciding level. A nonempty
  conflict_details cell therefore does not necessarily imply exclusion.
- Example: site=hospital_a, ZIP=323, state=FL with a test rule for hospital_a
  and a train rule for 323 is assigned to test by the site rule. It is kept in
  a test run and excluded in a train run. If hospital_a itself occurs in both
  rule lists, the case is unresolved and excluded from either split.
- If no rule matches, the case needs a new CSV entry and is excluded until one
  is saved. For callable usage, prompt_for_new_rules=False by default: no input
  is requested and neither rule CSV is edited. Pass True in an interactive
  terminal to group unmatched cases and confirm saving all their available
  site, ZIP, and state information together in one row per geography group.
  The destination CSV comes directly from dataset_split; no rule-type or
  train/test question is asked. The script previews all new rows and asks once
  to save them, avoids duplicate entries, reloads, and reevaluates. Choose n
  to leave unmatched cases excluded. Redirected/noninteractive stdin never
  prompts. Missing ZIPs and
  rule conflicts are reported rather than prompted for assignment.
- Filtering runs after series selection, including manual overrides and an
  empty criteria list. Excluded study keys remain present with empty lists.
  The tier CSV uses the returned, filtered mapping.
- The ZIP-filter summary evaluates only cases still containing selected series.
  Cases already removed by validation, selection, or tier filtering are marked
  skipped and counted separately. The summary reports cases kept, cases removed
  at this stage (forbidden + unresolved), and earlier exclusions. A reason
  breakdown distinguishes opposite-list site/ZIP/state rules, missing ZIPs,
  missing study mappings, conflicts, and required new entries. Metadata collation
  counts describe all source files, rather than just this dataset's candidates.
- When output_json_path is provided, the final mapping is saved there, with
  <output_stem>_zip_metadata.csv (case_id, site, zipcode, state, source_files) and
  <output_stem>_zip_filter_report.csv beside it. There is one row per case,
  including skipped cases. Decision and plain-language explanation come first,
  followed by reason codes, requested/assigned splits, input/output counts,
  geography, conflicts, matching train/test rules with file/row references,
  and metadata source locations (including state provenance). Cases requiring
  new rules name the destination CSV in their explanation. Unresolved source
  rows are saved separately in <output_stem>_zip_metadata_issues.csv, with
  identifiers, candidate cases, geography, reasons, and source file/sheet/row.
  Summary counts and exclusion-reason breakdowns remain in the terminal.
  Values are separated by semicolons and missing fields are blank.
  Without output_json_path, filtering still runs and prints summary counts,
  but does not save audit files. Shared collation always refreshes
  <metadata_folder>/all_metadata_by_case.json, including demographics and
  geography candidates/provenance. Inputs are rebuilt each run; previous JSON
  and *_zip_metadata.csv exports are excluded from source discovery, as are
  the ZIP/tier filter CSVs and ZIP metadata issues CSVs.

Reading decisions and reason codes:
- Execution order within Step 2 is best-series selection/manual overrides,
  patient deduplication, minimum tier (if enabled), then geography (if enabled).
  Each report is a snapshot of its own stage. A tier-stage kept case may be
  excluded later by geography; the final mapping is the final outcome.
- ZIP decision=kept means assigned_split equals requested_split. excluded means
  the opposite split owns the matching rule. unresolved means no split could
  be assigned, and the case is also removed from the requested run. skipped
  means the incoming series list was already empty and no rules were checked.
- reason_code records the classification result. exclusion_reason records why
  an active case was removed: forbidden_by_opposite_list for opposite-split
  matches, otherwise the unresolved reason. Kept/skipped rows leave it blank.
  Thus matched_site/matched_zipcode/matched_state can appear on kept OR excluded
  rows: inspect the requested and assigned splits to understand the outcome.
- Missing data reasons:
    missing_metadata: no entry was linked to this case from that run's source
      files. A ZIP visible in another file does not help unless the file is in
      metadata_folder and the row can be joined to this case.
    missing_zipcode: a case entry exists but contains no ZIP candidates.
    invalid_zipcode: ZIP candidates exist, but none normalize to a usable ZIP.
    new_rule_required: usable geography passed the checks but no rule matches;
      add its available geography to the requested split's rule CSV.
- Conflicts are distinct:
    conflicting_identity: source study/row/accession identifiers could not be
      reconciled; the report identifies the implicated source locations.
    conflicting_site_metadata / conflicting_state_metadata: multiple normalized
      candidate values at that level, when that level is reached.
    conflicting_zipcode_metadata: multiple ZIP prefixes, or a mix of usable
      and invalid ZIP candidates, when ZIP matching is reached.
    conflicting_rules: both train and test match at the first matching level;
      both rule columns show their field/value and source file/row references.
  With no usable ZIP, missing_zipcode/invalid_zipcode is returned before identity
  checks. Otherwise identity conflicts are checked before site/ZIP/state rules.
- no_selected_series means the case arrived empty. In the ZIP report it is
  skipped. In the tier report it has case_decision=excluded and blank series
  fields; the tier console summary counts it as already empty, not newly
  excluded for a low tier. For nonempty tier inputs, meets_minimal_tier means
  at least one series passes; below_minimal_tier means none passes. Series rows
  carry their individual reason codes independently of the case decision.
- source_locations describes metadata file/sheet/row provenance; row numbers
  are table row numbers with the header counted as row 1, not physical line
  numbers in a CSV with multiline cells. ZIP metadata issues CSVs retain rows
  whose study could not be resolved, including candidate study IDs where known.

Readable report CSVs:
- Rows are sorted by case ID (then series path for tier reports), encoded as
  UTF-8, and quoted using standard CSV rules. No cells contain nested JSON.
  Import case IDs and ZIP columns as text in spreadsheets to preserve long
  identifiers and ZIP prefixes such as 005. The CSV itself preserves them.
- Fresh runs write CSV filter reports instead of JSON filter reports. Final
  mapping JSON, patient-deduplication reports, and the existing *_tiers.csv and
  *_zip_metadata.csv keep their formats. Existing JSON files are not deleted.
  An old JSON can therefore disagree with a newer CSV. Check timestamps and
  source_locations before comparing: rerunning the pipeline with new metadata
  updates the CSV, while a preserved JSON still describes its earlier inputs.
- Convert historical filter reports without reading DICOMs or rerunning filters:
    python -m rsip.scripts.dataset_preparation.filter_reports debug
  Replace debug with the directory containing the reports. Only files matching
  *_zip_filter_report.json and *_tier_filter_report.json directly in that
  directory are converted. The command writes matching CSVs and ZIP metadata
  issues CSVs, leaves JSON originals intact, and can be rerun to refresh CSVs.
  Optional fields missing in older reports produce blank cells.
  Conversion uses only the JSON snapshot and overwrites matching CSVs. It does
  not read current metadata/rules or reevaluate cases; avoid converting an old
  JSON over a newer pipeline report that you want to retain.

Example:
best_mapping = select_best_series_by_criteria(
    mapping,
    minimal_tier="Medium",
    dataset_split="train",
    metadata_folder="/NAS/Medical/Lungs/Medtronic/lung_seg/metadatas/metadatas_gradient",
    output_json_path="debug/best_series_mapping_train.json",
    prompt_for_new_rules=True,  # Interactive terminal only; saves chosen rules.
)

Step 3: Aggregate metadata spreadsheets
Script: common.py
Function: collate_metadata(metadata_folder)
Purpose: Refreshes all_metadata_by_case.json from all .xlsx/.csv sources in one
         folder. Returns (metadata_by_study_uid, diagnostics). The geography
         filter uses this same collator, so its artifact can be reused directly
         for case generation without repeating this step.
Input required:
- Directory containing all demographic and geography source spreadsheets
Output:
- all_metadata_by_case.json in that directory, keyed directly by study UID
Notes:
- Every call rebuilds from source files, reflecting changed/deleted rows and
  values. An empty source folder writes an empty mapping. Files in subfolders
  are not scanned. JSON, *_zip_metadata.csv, and Excel lock files are ignored.
- Non-geography fields use the first nonempty value in sorted file order,
  workbook sheet order, then row order. ZIP/state scalars are null when
  disputed; candidate lists, source locations, and identity conflicts remain
  available for filtering and diagnosis. Invalid ZIPs also prevent a ZIP scalar.
- Replacement is atomic: read/write failures leave the previous artifact intact.
- aggregate_excel_metadata_into_json(folder, output_path=None) remains available
  and returns the mapping alone. A custom output_path receives an additional
  JSON copy; the canonical artifact in the source folder is always refreshed.
- generate_case_metadata(..., all_metadata_path=folder / "all_metadata_by_case.json")
  consumes the artifact unchanged. Keep any separately enriched output under a
  different filename; collation always rebuilds the canonical file from sources.

Step 4: Enrich and filter metadata
Script: dataset_statistics.py
Functions:
- add_metadata_from_series(...) (adds manufacturer/series_description/slices from DICOM)
- plot_metadata_histograms(...) (visual inspection)
- filter_mapping_by_stats(...) (exclude cases by metadata values and optionally keep only selected zip codes)
Input required:
- all_metadata_by_case.json
- best series mapping JSON
- raw DICOM root (so series IDs can be resolved to DICOM headers)
Output:
- enriched metadata JSON
- filtered best-series mapping JSON

Step 5: Convert DICOM to NIfTI
Script: generate_NAS_dataset.py
Functions:
- load_series_folders_from_json(...)
- process_dicom_folders(...)
Output: CT.nii.gz per case in the output dataset.
Input required:
- filtered best-series mapping JSON (or unfiltered)
- raw DICOM root
- output directory for NIfTI dataset

Step 6 (optional): Create initial segmentations
Script: create_initial_segmentations.py
This script runs model inference and splits labels into per-structure masks.
It is optional and typically run after CT.nii.gz is ready.
Input required:
- Processed dataset root with CT.nii.gz per case
- Model names and GPU configuration (see script)

Step 7: Save per-case metadata files
Script: save_case_metadatas.py
Function: generate_case_metadata(...)
Output:
- case_metadata.json in each case folder
- dicom_metadata.txt in each case folder
- case_metadata_report.json summary
Input required:
- processed dataset roots (folders with CT.nii.gz per case)
- raw DICOM root (for DICOM tags)
- aggregated metadata JSON (from Step 3/4)
- case-to-series mapping JSON (from Step 2/4)

Step 8 (optional): Generate ctvolume files
Script: generate_ctvolumes.py
Function: generate_ctvolumes(...)
Purpose: Creates binary ctvolume files from CT.nii.gz for debugging/visualization.
Output:
- ctvolume file in each case folder
Input required:
- processed dataset roots (folders with CT.nii.gz per case)
Parameters:
- max_workers: Number of parallel threads (default: auto)
- show_progress: Display progress bar (default: True)
- overwrite: Overwrite existing ctvolume files (default: False)


Example Pipeline Script
-----------------------
This example follows the flow above and uses the functions from each script.
Adjust paths and filters for your dataset.

```python
from pathlib import Path

from rsip.scripts.dataset_preparation.filter_raw_dicoms import (
    extract_tars_in_all_subfolders,
    map_studies_to_valid_series,
    select_best_series_by_criteria,
    print_valid_series_stats,
)
from rsip.scripts.dataset_preparation.common import collate_metadata
from rsip.scripts.dataset_preparation.dataset_statistics import (
    add_metadata_from_series,
    plot_metadata_histograms,
    filter_mapping_by_stats,
)
from rsip.scripts.dataset_preparation.generate_NAS_dataset import (
    load_series_folders_from_json,
    process_dicom_folders,
)
from rsip.scripts.dataset_preparation.save_case_metadatas import generate_case_metadata
from rsip.scripts.dataset_preparation.generate_ctvolumes import generate_ctvolumes

# ---- Paths to edit ----
RAW_ROOT = Path(r"C:\Users\noaml.Noam_Lerner\Documents\Medtronic_raw")
METADATA_FOLDER = RAW_ROOT  # Place demographic and geography source tables here.
DEBUG_DIR = Path("debug")
ZIPCODE_MAP_CSV_PATH = RAW_ROOT / "zip" / "manifest_w_deid_zips_naga_3_27_2026.csv"
NIFTI_OUT = Path(r"C:\Users\noaml.Noam_Lerner\Documents\Medtronic_converted")
PROCESSED_DATASETS = [
    Path(r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\data_nii"),
    Path(r"Y:\NAS\Medical\Lungs\Medtronic\lung_seg\test_data_nii"),
]

DEBUG_DIR.mkdir(parents=True, exist_ok=True)

# 0) (Optional) extract tar archives
# extract_tars_in_all_subfolders(RAW_ROOT, delete_tars=False, max_workers=12)

# 1) Build valid series mapping
valid_mapping_path = DEBUG_DIR / "valid_series_mapping.json"
valid_mapping = map_studies_to_valid_series(
    RAW_ROOT,
    min_slices=150,
    max_spacing=2.0,
    max_workers=12,
    output_json_path=valid_mapping_path,
    # failure_report_json_path can be omitted; this writes
    # valid_series_mapping_failure_report.json next to valid_mapping_path.
)
print_valid_series_stats(valid_mapping)

# 2) Select best series per case
series_criteria = [
    "voxels",
    "lung_kernel",
    "kernel",
    "lung_description",
    "spacing",
    "image_type",
    "identical_hu",
]
manual_best_series = {
    # "case_id": "series_id",
}
best_mapping_path = DEBUG_DIR / "best_series_mapping.json"
best_mapping = select_best_series_by_criteria(
    valid_mapping,
    criteria=series_criteria,
    manual_best_series=manual_best_series,
    max_workers=12,
    output_json_path=best_mapping_path,
    show_progress=True,
)
print_valid_series_stats(best_mapping, label="Best series per study:")

# 3) Collate spreadsheet metadata (also refreshed by enabled geography filtering)
all_metadata_path = METADATA_FOLDER / "all_metadata_by_case.json"
metadata, diagnostics = collate_metadata(METADATA_FOLDER)

# 4) Enrich metadata from DICOM headers (manufacturer/series_description/slices)
enriched_metadata_path = RAW_ROOT / "additional_metadata_by_case_updated.json"
add_metadata_from_series(
    metadata_json_path=all_metadata_path,
    best_series_json_path=best_mapping_path,
    raw_dicom_path=RAW_ROOT,
    output_json_path=enriched_metadata_path,
)

# 5) Visualize and filter mapping by metadata
# plot_metadata_histograms(
#     metadata_json_path=enriched_metadata_path,
#     best_series_json_path=best_mapping_path,
#     exclude_categories={
#         "imputed_ethnicity": "GreaterEuropean",
#         "imputed_race": "Non-hispanic White",
#     },
#     exclude_mode="and",
# )

filtered_mapping_path = DEBUG_DIR / "best_series_mapping_filtered.json"
filter_mapping_by_stats(
    mapping_json_path=best_mapping_path,
    metadata_json_path=enriched_metadata_path,
    zipcode_map_csv_path=ZIPCODE_MAP_CSV_PATH,
    include_zip_codes={"272", "923"},
    exclude_categories={
        "imputed_ethnicity": "GreaterEuropean",
        "imputed_race": "Non-hispanic White",
    },
    exclude_mode="and",
    output_json_path=filtered_mapping_path,
)

# 6) Convert DICOM series to NIfTI (CT.nii.gz)
dicom_folders = load_series_folders_from_json(filtered_mapping_path)
process_dicom_folders(
    root_dir=RAW_ROOT,
    out_dir=NIFTI_OUT,
    dicom_folders=dicom_folders,
    max_workers=14,
)

# 7) (Optional) Run initial segmentation models
# See create_initial_segmentations.py for model-based generation.

# 8) Save per-case metadata files inside processed dataset
generate_case_metadata(
    dataset_roots=[str(p) for p in PROCESSED_DATASETS],
    raw_dataset_root_dir=RAW_ROOT,
    all_metadata_path=enriched_metadata_path,
    case_series_mapping_path=filtered_mapping_path,

# 9) (Optional) Generate ctvolume files for debugging/visualization
generate_ctvolumes(
    dataset_roots=PROCESSED_DATASETS,
    max_workers=24,
    show_progress=True,
    overwrite=False,
)
)
```


Troubleshooting Notes
---------------------
- If mapping JSONs are empty, verify the raw DICOM layout and that the
  DICOM files are either directly inside each series folder or inside an
  "instances" child folder.
- If a case has multiple valid series and still ties after criteria,
  use manual_best_series to force the desired series.
- If metadata files are missing required columns, aggregation will fail.
- If NIfTI already exists, conversion skips that case by design.
