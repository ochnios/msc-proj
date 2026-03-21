# Adrenal Gland Segmentation & Enhancement – Experiment Pipeline

This repository contains the experiment pipeline for a master's thesis project on adrenal gland analysis from CT volumes. The pipeline has two main stages:

* **`total_seg.py`**: runs TotalSegmentator to generate organ segmentations
* **`seg_enhance.py`**: computes radiomics-based enhancement maps inside a chosen segmentation ROI

## Environment and Python versions

Because of library compatibility, the pipeline is intended to run in **two separate Python environments**:

* **Total volume segmentation (`total_seg.py`)**
  * **Python**: **3.12** (as tested)
  * **Requirements file**: `requirements-total-seg.txt`
  * Install with, for example:

    ```bash
    python -m venv .venv312
    .venv312\Scripts\activate  # Windows PowerShell / CMD
    pip install -r requirements-total-seg.txt
    ```

* **Segmentation enhancement maps (`seg_enhance.py`)**
  * **Python**: **3.9** (required for `pyradiomics`)
  * **Requirements file**: `requirements-seg-enhance.txt`
  * Install with, for example:

    ```bash
    python -m venv .venv39
    .venv39\Scripts\activate  # Windows PowerShell / CMD
    pip install -r requirements-seg-enhance.txt
    ```

You can then follow a workflow similar to `process.ps1`: first activate the **Python 3.12** environment and run `total_seg.py`, then activate the **Python 3.9** environment and run `seg_enhance.py` on the generated segmentation.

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

**Purpose**: compute enhancement / texture feature maps inside a segmentation-defined ROI with an optional physical margin around the ROI. The script uses **PyRadiomics** voxel-based features plus an intensity map and outputs normalized feature maps by default (with optional raw maps).

**Key defaults:**

* Default label IDs (TotalSegmentator adrenal glands): `[8, 9]`
* Default output root: `outputs`
* Default margin: `5.0` mm
* Default crop padding: `3` voxels around the dilated ROI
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

* **`--margin-mm FLOAT`** (optional):
  * Physical dilation margin (in millimetres) applied to the ROI mask.
  * **Default**: `5.0`.
  * `0` means use only the exact ROI with no dilation.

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
  * `<case_id>[-margin-Xmm]_<labels>_<feature>_norm01.nii.gz` – values normalized to \[0, 1] based on percentiles inside the ROI.
  * `<case_id>[-margin-Xmm]_<labels>_<feature>_raw.nii.gz` – raw feature values, masked to the analysis region (**saved only with `--raw`**).

* **Masks**:
  * `<case_id>[-margin-Xmm]_<labels>_roi_mask.nii.gz` – mask of the original ROI.
  * `<case_id>[-margin-Xmm]_<labels>_analysis_mask.nii.gz` – dilated analysis mask.

All paths are written into the chosen `--output-dir`.

**Example usages:**

Compute all default features for adrenal labels `[8, 9]` with 5 mm margin (normalized maps only):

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

Restrict to `intensity` and `sumentropy` only, with a 3 mm margin and custom output directory:

```bash
python seg_enhance.py \
  --image outputs/AC4244c66/AC4244c66.nii.gz \
  --segmentation outputs/AC4244c66/AC4244c66.nii.gz \
  --features intensity sumentropy \
  --margin-mm 3.0 \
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
