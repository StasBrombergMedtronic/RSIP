# RSIP Benchmark — Runbook

Runbook for `run_benchmarks.py`. Compares GT vs PRED segmentation and computes metrics for `pleura`, `blood_vessel`, and `lesion`.

The runner is **config-driven**: all inputs are read from a JSON config ([run_benchmarks_cfg.json](run_benchmarks_cfg.json)) — no code editing required.

Full walkthrough with a diagram: [benchmark_pipeline_guide.html](benchmark_pipeline_guide.html).

---

## Pipeline overview

```
Stage 1 (automated)   Stage 2                     Stage 3
annotations ──► GT    CT\ctvolume ──► model ──► PRED   GT + PRED ──► benchmark ──► *_results.csv
convert_files.py      medtronic_prediction_example.py   run_benchmarks.py
```

- **Stage 1** — merges annotations into `correctred_annotation.vtk`. Automated; no need to run manually.
- **Stage 2** — generates predictions. Run `python -m rsip.scripts.models.medtronic_prediction_example --cases-root /path/to/cases` (each case needs `CT\ctvolume`; predictions go to `<cases-root>\PRED2`).
- **Stage 3** — runs the benchmark (this document).

---

## Running the benchmark (Stage 3)

### 1. Required folder layout

```
{data_dir}\{case}\correctedGT\correctred_annotation.vtk   # GT (under the correctedGT subfolder)
{pred_dir}\{case}\seg.npy                                 # PRED
{gt_dir}\{case}\Lesions\lesions_overlap.seg.nrrd          # review labels; required when lesion filtering is on
```

- GT is loaded from any of: `.vtk` / `.nii.gz` / `.nii` / `.seg.nrrd`.
- PRED is always `seg.npy`.

### 2. Edit `run_benchmarks_cfg.json`

| Key | Description | Example |
|-----|-------------|---------|
| `data_dir` | Root data directory: one folder per case (GT, `CT\ctvolume`, review NRRD) | `/path/to/data` |
| `gt_dir` | GT directory; `null` falls back to `data_dir` | `null` |
| `pred_dir` | PRED directory | `/path/to/predictions` |
| `output_dir` | Results destination (a timestamped subfolder is created); `null` prints only | `/path/to/output` |
| `cases_ids` | **Which cases to run** — list of case IDs, or `null` for all | `["122","137"]` / `null` |
| `gt_seg_filename` | GT filename without extension | `"correctred_annotation"` |
| `gt_subfolder` | Per-case subfolder holding the GT | `"correctedGT"` |
| `pred_seg_filename` | PRED filename without extension | `"seg"` |
| `enabled_benchmarks` | **Which benchmarks to run** — any subset of `pleura`, `blood_vessel`, `lesion` | `["pleura","lesion"]` |
| `include_maybe` | Include GT lesions marked `maybe` | `false` |
| `include_not_a_nodule` | Include GT lesions marked `not a nodule` | `false` |

#### Choosing which benchmarks to run

Set `enabled_benchmarks` to any subset of the available benchmarks. Only the listed ones are executed.

```jsonc
"enabled_benchmarks": ["pleura", "blood_vessel", "lesion"]   // run all three
"enabled_benchmarks": ["lesion"]                             // run lesion only
```

#### Choosing which cases to run

Set `cases_ids` to a list of case IDs to run a subset, or `null` to run **every** case found in both the GT and PRED directories.

```jsonc
"cases_ids": null              // run all available cases
"cases_ids": ["122", "137"]    // run only these two cases
```

### 3. Run

```powershell
cd <repo>\v2\src\python
python -m evo.benchmarks.run_benchmarks
```

Use a different config file with `--config`:

```powershell
python -m evo.benchmarks.run_benchmarks --config path\to\my_cfg.json
```

> `-m` from `v2/src/python` is required — `evo` is a namespace package (no `__init__.py`).

---

## Config files (JSON)

- Pleura: `../pleura_detection/benchmark/pleura_det_eval_cfg.json`
- Blood vessel: `../blood_vessel_segmentation/benchmark/blood_vessel_det_eval_cfg.json` (vessel labels; `filter_by_gt_pleura` intersects the vessel masks with the GT pleura mask)
- Lesion: `../lesion_detection/benchmark/lesion_det_eval_cfg.json`
  - `iou_threshold`: voxel IoU a matched lesion needs to count toward `pct_iou>=0.70[%]` (L2 requirement).
  - The runner's `include_maybe` / `include_not_a_nodule`: `false` drops GT lesions covered by that review label (and their matched predictions). Both `true` disables filtering. See [the lesion filter README](../lesion_detection/benchmark/README.md).
  - The review NRRD is read from each case folder: `{gt_dir}\{case}\{nrrd_relative}` (default `Lesions/lesions_overlap.seg.nrrd`). With filtering on, a missing or unreadable NRRD fails that case (it is listed under `Skipped`).

---

## Output

If `output_dir` is set, a subfolder `{output_dir}\{YYYYMMDD_HHMMSS}\` is created containing one CSV per enabled benchmark:

- `pleura_results.csv`
- `blood_vessel_results.csv`
- `lesion_results.csv`

If `output_dir` is `null`, results are printed to the console only. Failed cases are skipped and listed at the end (`Skipped ...`).
