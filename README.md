# Lungs

CPMNetV2 lesion detection uses the normal model commands; see the
[CPMNetV2 integration guide](rsip/docs/cpmnetv2.md).

## Background

This repository provides code for automated segmentation lungs CT images, as well as extracting centerlines along the segmented vessels.
Segmentation is acheived using deep learning, while centerline extraction uses only classical algorithms.

## Installation

### Development Environment

#### Devcontainer

First, open `.devcontainer/devcontainer.json` and review settings related to user and filesystem to make sure they suit your case i.e. `runArgs.user`, `mounts`.

Then, use it to build and launch a fresh devcontainer using your IDE of choice.

#### Directly On Host OS

Create and activate a new Python virtual environment using your virtual environment system of choice.

Then, install dependencies:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

> We do not include `torch` in the `requirements.txt` because it comes preinstalled with the base Docker image (which is not used in this option).

Finally, configure your IDE to use the newly created Python environment.

### ClearML

If you have ClearML installed and are planning to use it as your experiment manager, create a `.env` file inside the root directory and fill it's URLs and credentials:

```bash
CLEARML_API_HOST=
CLEARML_WEB_HOST=
CLEARML_FILES_HOST=
CLEARML_API_ACCESS_KEY=
CLEARML_API_SECRET_KEY=
```

### Demo App

See `scripts/gui/setup.sh` below.

## Entrypoints

### Segmentation

#### `scripts/models/download_model.py`

A utility script that downloads an experiment's model weights and configuration from ClearML to the local filesystem.

#### `scripts/models/prepare.py`

This script is a preliminary step of the model training process. It takes all the raw data and transforms it to the form expected by the training script (e.g. normalizing orientation and splitting volumes into smaller patches).

Held-out test cases are defined in `rsip/data/test_set_cases.csv` and are excluded during preparation even though they now reside alongside the rest of the raw cases.

The particular transformations depend on the `data` section of the relevant configuration, and the transformed dataset would be stored seperately for each data configuration combination.

See `rsip/config/README.md` for the experiment config reference, including label/output-channel semantics and all top-level config fields.

#### `scripts/models/train.py`

This script does the actual model training. Note that the dataset the training code will look for is again dependent on the `data` section of the relevant config, so make sure
that you have recently ran `scripts/models/prepare.py` with the same data configuration as you are running the training with.

The training process also reports results to the selected experiment manager (e.g. model weights, configuration, metrics, vessel segmentation predictions on the full-scan ClearML set listed in `rsip/data/test_cases_for_clearml.txt`, visualizations of vessel segmentation predictions on training and validation patches).

#### `scripts/models/predict.py`

This script allows the user to run vessel segmentation predictions on one or many input CT files, taking model weights and configuration either from local filesystem or directly from the experiment manager.

Specfically, this script has multiple subcommands suitable for different combinations of singe vs. many input CTs and model and configuration from experiment manager vs. from local filesystem:

```bash
python scripts/models/predict.py many-using-experiment-name
python scripts/models/predict.py one-using-experiment-name
python scripts/models/predict.py many-using-model-path
python scripts/models/predict.py one-using-model-path
```

Multi-model inference is supported in both `many-*` commands using
comma-separated experiment names:

- `many-using-model-path`: `--additional-experiments "exp_a,exp_b"`
- `many-using-experiment-name`: `--additional-experiments "exp_a,exp_b"`

Additional models are merged automatically:

- existing `segmentation_fnames` are overwritten by the additional model.
- new `segmentation_fnames` are appended as new label IDs on top of
	existing predictions.

The prediction pipeline performs a single preprocessing pass (including HU
standardization), runs all models sequentially on the same preprocessed input,
and performs a single postprocessing pass on the final merged segmentation.
Per-model completion and total case prediction time are logged.

Prediction logs also include a sampled peak-memory summary for the prediction
process. GPU memory uses NVML per-process accounting when the NVIDIA driver
exposes it. On platforms such as Windows WDDM where NVML reports `N/A` for
per-process VRAM, the pipeline falls back to local allocator statistics,
combining PyTorch CUDA memory with CuPy device-pool usage when relevant.

##### `scripts/evaluate.py`

TODO
