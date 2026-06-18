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
- Metadata spreadsheets (.xlsx / .csv) with required columns:
  study_instance_uid, state, imputed_ethnicity, imputed_race, patient_sex,
  parsed_patient_age, manufacturer, slices, series_description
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
  voxels, kernel, lung_description, spacing, image_type, identical_hu
- You can override per-case with manual_best_series.
Input required:
- valid series mapping JSON from Step 1
- optional manual_best_series dict
Output:
- case -> chosen series mapping (JSON)

Step 3: Aggregate metadata spreadsheets
Script: common.py
Function: aggregate_excel_metadata_into_json(...)
Purpose: Merges all .xlsx/.csv files in a folder into all_metadata_by_case.json.
Input required:
- Directory containing the metadata spreadsheets
Output:
- all_metadata_by_case.json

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
from rsip.scripts.dataset_preparation.common import aggregate_excel_metadata_into_json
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

# 3) Aggregate spreadsheet metadata
all_metadata_path = RAW_ROOT / "all_metadata_by_case.json"
aggregate_excel_metadata_into_json(RAW_ROOT, output_path=all_metadata_path)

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
