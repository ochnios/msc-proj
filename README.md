# Adrenal Gland Segmentation & Enhancement – Experiment Pipeline

This repository contains the experiment pipeline for a master's thesis project on adrenal gland analysis from CT volumes. The pipeline has two main stages:

* **`total_seg.py`**: runs TotalSegmentator to generate organ segmentations
* **`seg_enhance.py`**: computes radiomics-based enhancement maps inside a chosen segmentation ROI

## Environment and Python versions

Because of library compatibility, the pipeline is intended to run in **two separate Python environments**:

* **Total volume segmentation and contrast evaluation (`total_seg.py`, `contrast_eval.py`)**
  * **Python**: **3.14** (as tested)
  * **Requirements file**: `requirements.txt`
  * Install with, for example:

    ```bash
    python -m venv .venv
    .venv\Scripts\activate  # Windows PowerShell / CMD
    pip install -r requirements.txt
    ```

* **Segmentation enhancement maps (`seg_enhance.py`, PyRadiomics)**
  * **Python**: **3.9** (required for `pyradiomics`)
  * **Requirements file**: `requirements-pyradiomics.txt`
  * Install with, for example:

    ```bash
    python -m venv .venv-pyradiomics
    .venv-pyradiomics\Scripts\activate  # Windows PowerShell / CMD
    pip install -r requirements-pyradiomics.txt
    ```

The `pipeline.ps1` workflow activates the **Python 3.14** environment from `.venv` for `total_seg.py`, the **Python 3.9** environment from `.venv-pyradiomics` for `seg_enhance.py`, and returns to `.venv` for `contrast_eval.py`.

## Pipeline steps

### 1. Total volume segmentation – `total_seg.py`

**Purpose**: run TotalSegmentator on a CT case, starting either from a DICOM series folder or from an existing NIfTI volume. Optionally restricts the segmented structures to a subset of ROIs and controls CPU/GPU inference.

**Key defaults:**

* Default output root: `./outputs`
* Default task: `"total"`
* Default ROI subset: `["adrenal_gland_right", "adrenal_gland_left"]`
* Default multilabel output: `--ml` (enabled)
* Default device: `"cpu"`

**CLI arguments:**

* **`--image PATH`** (required):
  * Path to either:
    * a **DICOM folder** containing one CT series, or
    * a **NIfTI file** (`.nii` / `.nii.gz`).
  * If a folder is provided, it is converted to NIfTI in the output directory.

* **`--output-dir PATH`** (optional):
  * Output directory for this case.
  * **Default**: `outputs/<case_id>` where `<case_id>` is derived from the input filename or folder name.

* **`--task STRING`** (optional):
  * TotalSegmentator task (e.g. `"total"`, `"body"`, ...).
  * **Default**: `"total"`.

* **`--roi-subset ROI [ROI ...]`** (optional):
  * List of ROI names to segment, as defined by TotalSegmentator.
  * **Default**: `["adrenal_gland_right", "adrenal_gland_left"]`.
  * If empty, TotalSegmentator will segment all structures for the chosen task.

* **`--ml` / `--no-ml`** (optional boolean flag pair):
  * Controls whether to save the segmentation as a **multilabel** file.
  * **Default**: `--ml` (multilabel enabled).

* **`--device {cpu,cuda}`** (optional):
  * Inference device:
    * `"cpu"` – run on CPU.
    * `"cuda"` – run on GPU; requires PyTorch with CUDA and an available GPU.
  * **Default**: `"cpu"`.

**Example usages:**

Run segmentation from a DICOM folder (CPU):

```bash
python total_seg.py \
  --image path/to/dicom_series_folder
```

Run segmentation from an existing NIfTI file on GPU, adrenal glands only:

```bash
python total_seg.py \
  --image data/AC4244c66.nii.gz \
  --roi-subset adrenal_gland_right adrenal_gland_left \
  --device cuda
```

Change the output directory explicitly:

```bash
python total_seg.py \
  --image data/AC4244c66.nii.gz \
  --output-dir outputs/AC4244c66_custom
```

### 2. Segmentation enhancement maps – `seg_enhance.py`

**Purpose**: compute enhancement / texture feature maps inside a segmentation-defined ROI. The script uses **PyRadiomics** voxel-based features plus an intensity map and outputs normalized feature maps by default (with optional raw maps).

**Key defaults:**

* Default label IDs (TotalSegmentator adrenal glands): `[8, 9]`
* Default output root: `outputs`
* Default crop padding: `3` voxels around the ROI
* Normalization percentiles inside the ROI: `0.5`–`99.5`
* Default feature set:
  * `intensity`
  * `sumentropy`
  * `rootmeansquared`
  * `gldm_glnu`
  * `glrlm_glnu`
* Default PyRadiomics settings:
  * `binWidth = 25`
  * `kernelRadius = 2`
  * `voxelBatch = -1` (process all voxels at once)
  * `maskedKernel = True`
  * `label = 1`
  * `force2D = False`

**CLI arguments:**

* **`--image PATH`** (required):
  * Path to the original CT volume as NIfTI (`.nii.gz` recommended).

* **`--segmentation PATH`** (required):
  * Path to the segmentation volume (`.nii.gz`) in the same shape/space as `--image`.
  * Typically this is the output from `total_seg.py`.

* **`--output-dir PATH`** (optional):
  * Output directory.
  * **Default**: `outputs/<case_id>`, where `<case_id>` is derived from `--image`.

* **`--labels ID [ID ...]`** (optional):
  * Integer label IDs in the segmentation volume to define the ROI (e.g. TotalSegmentator labels for adrenal glands).
  * **Default**: `[8, 9]`.

* **`--features NAME [NAME ...]`** (optional):
  * List of feature maps to compute. Allowed values (case-insensitive):
    * `intensity`
    * `sumentropy`
    * `rootmeansquared`
    * `gldm_glnu`
    * `glrlm_glnu`
  * **Default**: all of the above.

* **`--bin-width FLOAT`** (optional):
  * PyRadiomics intensity bin width.
  * **Default**: `25`.

* **`--kernel-radius INT`** (optional):
  * PyRadiomics voxel kernel radius.
  * **Default**: `2`.

* **`--voxel-batch INT`** (optional):
  * PyRadiomics voxel batch size for voxel-based feature extraction.
  * **Default**: `-1` (disable batching, process all voxels in one pass).
  * Use smaller positive values to reduce peak RAM usage (especially for heavier maps such as `glrlm_glnu`), at the cost of longer runtime.

* **`--raw`** (optional flag):
  * Also save raw feature maps (`*_raw.nii.gz`) in addition to normalized maps.
  * If not provided, only normalized (`*_norm01.nii.gz`) feature maps are saved.

**Outputs:**

For each selected feature and label set, the script saves:

* **Feature maps**:
  * `<case_id>_<labels>_<feature>_norm01.nii.gz` – values normalized to \[0, 1] based on percentiles inside the ROI.
  * `<case_id>_<labels>_<feature>_raw.nii.gz` – raw feature values, masked to the analysis region (**saved only with `--raw`**).

* **Masks**:
  * `<case_id>_<labels>_roi_mask.nii.gz` – mask of the original ROI.

All paths are written into the chosen `--output-dir`.

**Example usages:**

Compute all default features for adrenal labels `[8, 9]` (normalized maps only):

```bash
python seg_enhance.py \
  --image outputs/AC4244c66/AC4244c66.nii.gz \
  --segmentation outputs/AC4244c66/AC4244c66.nii.gz
```

Compute the same set but also save raw feature maps:

```bash
python seg_enhance.py \
  --image outputs/AC4244c66/AC4244c66.nii.gz \
  --segmentation outputs/AC4244c66/AC4244c66.nii.gz \
  --raw
```

Restrict to `intensity` and `sumentropy` only with a custom output directory:

```bash
python seg_enhance.py \
  --image outputs/AC4244c66/AC4244c66.nii.gz \
  --segmentation outputs/AC4244c66/AC4244c66.nii.gz \
  --features intensity sumentropy \
  --output-dir outputs/AC4244c66_enhanced
```

Use different labels (e.g. for a different organ) and custom radiomics settings:

```bash
python seg_enhance.py \
  --image outputs/AC4244c66/AC4244c66.nii.gz \
  --segmentation outputs/AC4244c66/AC4244c66.nii.gz \
  --labels 20 21 \
  --bin-width 10 \
  --kernel-radius 3 \
  --voxel-batch 4000
```

### 3. Visualization board – `visual_eval.py`

**Purpose:** save a standardized four-panel axial board for one suspicious
adrenal case: HU, RMS, GLCM Sum Entropy, and GLRLM Gray Level
Non-Uniformity. It uses the raw feature maps generated with `--raw`.
The HU panel has a fixed HU scale, and the three feature panels share one
0–1 colorbar after their independent P1–P99 normalization.

**Required inputs:**

* `--hu-image` – CT image in HU.
* `--adrenal-mask` – binary mask of the analysed adrenal gland.
* `--candidate-roi` – binary suspicious candidate ROI mask.
* `--rms-map`, `--sumentropy-map`, `--glrlm-glnu-map` – raw radiomic maps.
* `--output` – output path ending in `.png` or `.pdf`.

All NIfTI arrays must have identical dimensions. The script runs in the
default Python 3.14 environment and requires Matplotlib.

```powershell
python visual_eval.py `
  --hu-image <hu_image.nii.gz> `
  --adrenal-mask <adrenal_mask.nii.gz> `
  --candidate-roi <candidate_roi.nii.gz> `
  --rms-map <rms_raw_map.nii.gz> `
  --sumentropy-map <sumentropy_raw_map.nii.gz> `
  --glrlm-glnu-map <glrlm_glnu_raw_map.nii.gz> `
  --output <visualization_board.png>
```

Use `--show` to open the figure interactively after it is saved.
