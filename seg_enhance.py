"""Segmentation enhance pipeline"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_dilation, generate_binary_structure
from radiomics import featureextractor


DEFAULT_LABEL_IDS = [8, 9]  # adrenal glands in TotalSegmentator
DEFAULT_OUTPUT_ROOT = Path("outputs")
DEFAULT_MARGIN_MM = 5.0
CROP_PAD_VOXELS = 3
NORM_P_LOW = 0.5
NORM_P_HIGH = 99.5
FEATURE_NAMES = (
    "intensity",
    "sumentropy",
    "rootmeansquared",
    "gldm_glnu",
    "glrlm_glnu",
)

RADIOMICS_FEATURE_SPECS = {
    "sumentropy": {
        "feature_class": "glcm",
        "feature_name": "SumEntropy",
        "log_label": "SumEntropy",
    },
    "rootmeansquared": {
        "feature_class": "firstorder",
        "feature_name": "RootMeanSquared",
        "log_label": "RootMeanSquared",
    },
    "gldm_glnu": {
        "feature_class": "gldm",
        "feature_name": "GrayLevelNonUniformity",
        "log_label": "GLDM GrayLevelNonUniformity",
    },
    "glrlm_glnu": {
        "feature_class": "glrlm",
        "feature_name": "GrayLevelNonUniformity",
        "log_label": "GLRLM GrayLevelNonUniformity",
    },
}

DEFAULT_RADIOMICS_SETTINGS = {
    "binWidth": 25,
    "kernelRadius": 2,
    "voxelBatch": -1,
    "maskedKernel": True,
    "label": 1,
    "force2D": False,
#    "resampledPixelSpacing": [0.5, 0.5, 0.5],
#    "interpolator": sitk.sitkBSpline,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def strip_nii_suffix(path: Path) -> str:
    """Return filename without .nii or .nii.gz suffix."""
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return path.stem


def np_to_sitk_with_ref(arr: np.ndarray, reference: sitk.Image) -> sitk.Image:
    """Convert a numpy array to a SimpleITK image with copied metadata."""
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(reference)
    return out


def normalize_inside_mask(
    arr: np.ndarray,
    stats_mask: np.ndarray,
    output_mask: Optional[np.ndarray] = None,
    p_low: float = 1.0,
    p_high: float = 99.0,
) -> tuple[np.ndarray, dict]:
    """Normalize values by mask percentiles and write into output mask."""
    if output_mask is None:
        output_mask = stats_mask

    out = np.zeros_like(arr, dtype=np.float32)
    vals = arr[stats_mask]
    if vals.size == 0:
        return out, {"n_voxels": 0}

    lo = float(np.percentile(vals, p_low))
    hi = float(np.percentile(vals, p_high))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(vals.min())
        hi = float(vals.max())
    denom = hi - lo
    if denom <= 0:
        out[output_mask] = 1.0
        return out, {
            "n_voxels": int(vals.size),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "p_low": lo,
            "p_high": hi,
        }

    clipped = np.clip(arr, lo, hi)
    norm = (clipped - lo) / denom
    out[output_mask] = norm[output_mask].astype(np.float32)
    return out, {
        "n_voxels": int(vals.size),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "p_low": lo,
        "p_high": hi,
    }


def keep_values_inside_mask(
    arr: np.ndarray,
    output_mask: np.ndarray,
) -> np.ndarray:
    """Keep original values inside the mask and zero elsewhere."""
    out = np.zeros_like(arr, dtype=np.float32)
    out[output_mask] = arr[output_mask].astype(np.float32)
    return out


def resolve_features(features: list[str]) -> list[str]:
    """Validate and deduplicate requested feature names."""
    resolved: list[str] = []
    for name in features:
        normalized = name.lower()
        if normalized not in FEATURE_NAMES:
            allowed = ", ".join(FEATURE_NAMES)
            raise ValueError(f"Unsupported feature '{name}'. Allowed values: {allowed}")
        if normalized not in resolved:
            resolved.append(normalized)
    return resolved


# ---------------------------------------------------------------------------
# Mask & crop helpers
# ---------------------------------------------------------------------------


def dilate_mask_mm(
    mask: np.ndarray,
    spacing_zyx: tuple[float, ...],
    margin_mm: float,
) -> np.ndarray:
    """Dilate a binary mask by an approximate physical margin."""
    min_spacing = min(spacing_zyx)
    iterations = max(1, int(np.ceil(margin_mm / min_spacing)))
    struct = generate_binary_structure(3, 1)
    return binary_dilation(mask, structure=struct, iterations=iterations).astype(np.bool_)


def compute_crop_region(
    mask_arr: np.ndarray,
    volume_shape: tuple[int, ...],
    pad_voxels: int = 3,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return padded bounding box as (index_zyx, size_zyx)."""
    coords = np.argwhere(mask_arr)
    mins = np.maximum(coords.min(axis=0) - pad_voxels, 0)
    maxs = np.minimum(coords.max(axis=0) + 1 + pad_voxels, np.array(volume_shape))
    index_zyx = tuple(int(x) for x in mins)
    size_zyx = tuple(int(maxs[i] - mins[i]) for i in range(3))
    return index_zyx, size_zyx


def crop_sitk(
    image: sitk.Image,
    index_zyx: tuple[int, ...],
    size_zyx: tuple[int, ...],
) -> sitk.Image:
    """Crop a SimpleITK image using zyx indices and sizes."""
    return sitk.RegionOfInterest(image, list(reversed(size_zyx)), list(reversed(index_zyx)))


def crop_numpy(
    arr: np.ndarray,
    index_zyx: tuple[int, ...],
    size_zyx: tuple[int, ...],
) -> np.ndarray:
    """Crop a numpy volume using zyx indices and sizes."""
    slices = tuple(slice(index_zyx[i], index_zyx[i] + size_zyx[i]) for i in range(3))
    return arr[slices].copy()


def align_voxel_map_to_reference_grid(
    voxel_img: sitk.Image,
    reference: sitk.Image,
) -> sitk.Image:
    """Align a trimmed voxel map onto the reference grid without interpolation."""
    if voxel_img.GetSize() == reference.GetSize():
        return voxel_img

    dest_index_xyz = reference.TransformPhysicalPointToIndex(voxel_img.GetOrigin())
    src_size_xyz = voxel_img.GetSize()
    ref_size_xyz = reference.GetSize()
    if any(
        dest_index_xyz[i] < 0 or dest_index_xyz[i] + src_size_xyz[i] > ref_size_xyz[i]
        for i in range(3)
    ):
        raise RuntimeError(
            "Trimmed voxel map cannot be pasted back to reference grid. "
            f"voxel_size={src_size_xyz}, reference_size={ref_size_xyz}, "
            f"destination_index={dest_index_xyz}"
        )

    aligned = sitk.Image(ref_size_xyz, voxel_img.GetPixelID())
    aligned.CopyInformation(reference)
    aligned = sitk.Paste(
        destinationImage=aligned,
        sourceImage=voxel_img,
        sourceSize=src_size_xyz,
        sourceIndex=[0, 0, 0],
        destinationIndex=list(dest_index_xyz),
    )
    return aligned


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------


def run_voxel_feature(
    image: sitk.Image,
    mask: sitk.Image,
    feature_class: str,
    feature_name: str,
    settings: dict,
) -> tuple[str, sitk.Image]:
    """Run a single voxel-based PyRadiomics feature and return image output."""
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.disableAllFeatures()
    extractor.enableImageTypeByName("Original")
    extractor.enableFeaturesByName(**{feature_class: [feature_name]})

    result = extractor.execute(image, mask, voxelBased=True)
    image_results = {k: v for k, v in result.items() if isinstance(v, sitk.Image)}
    if not image_results:
        raise RuntimeError(f"No voxel image returned for {feature_class}.{feature_name}")

    key = next(iter(image_results.keys()))
    voxel_img = image_results[key]
    # Pyradiomics voxel maps may be trimmed by the kernel radius.
    # Paste onto the reference grid to recover full size without interpolation.
    if voxel_img.GetSize() != image.GetSize():
        print(f"Aligning trimmed map from {voxel_img.GetSize()} to {image.GetSize()}")
        voxel_img = align_voxel_map_to_reference_grid(voxel_img, image)
    return key, voxel_img


def compute_radiomics_map(
    feature_id: str,
    image: sitk.Image,
    mask: sitk.Image,
    settings: dict,
) -> tuple[np.ndarray, str]:
    """Compute one configured radiomics map and return array plus feature key."""
    spec = RADIOMICS_FEATURE_SPECS[feature_id]
    print("Selected", spec["feature_class"], "feature:", spec["log_label"])
    try:
        map_key, map_img = run_voxel_feature(
            image=image,
            mask=mask,
            feature_class=spec["feature_class"],
            feature_name=spec["feature_name"],
            settings=settings,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to compute {spec['feature_class']}.{spec['feature_name']} "
            f"for '{feature_id}': {exc}"
        ) from exc
    map_arr = np.nan_to_num(sitk.GetArrayFromImage(map_img).astype(np.float32))
    return map_arr, map_key


def save_feature_outputs(
    output_dir: Path,
    base: str,
    labels_token: str,
    feature_name: str,
    raw_arr: np.ndarray,
    norm_arr: np.ndarray,
    analysis_mask_arr: np.ndarray,
    reference_image: sitk.Image,
    save_raw: bool,
) -> list[Path]:
    """Save normalized map and optionally raw map; return output paths."""
    norm_path = output_dir / f"{base}_{labels_token}_{feature_name}_norm01.nii.gz"
    sitk.WriteImage(np_to_sitk_with_ref(norm_arr, reference_image), str(norm_path))
    saved_paths = [norm_path]
    if save_raw:
        raw_path = output_dir / f"{base}_{labels_token}_{feature_name}_raw.nii.gz"
        raw_masked = keep_values_inside_mask(raw_arr, analysis_mask_arr)
        sitk.WriteImage(np_to_sitk_with_ref(raw_masked, reference_image), str(raw_path))
        saved_paths.append(raw_path)
    return saved_paths


def validate_input_paths(image_path: Path, seg_path: Path) -> None:
    """Ensure required image and segmentation input files exist."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not seg_path.exists():
        raise FileNotFoundError(f"Segmentation not found: {seg_path}")


def load_full_volumes(
    image_path: Path,
    seg_path: Path,
) -> tuple[sitk.Image, np.ndarray, np.ndarray]:
    """Load image and segmentation volumes and verify matching shapes."""
    img_sitk_full = sitk.ReadImage(str(image_path), sitk.sitkFloat32)
    seg_sitk_full = sitk.ReadImage(str(seg_path), sitk.sitkInt16)
    img_arr_full = sitk.GetArrayFromImage(img_sitk_full)
    seg_arr_full = sitk.GetArrayFromImage(seg_sitk_full)
    if img_arr_full.shape != seg_arr_full.shape:
        raise ValueError(
            f"Shape mismatch: image {img_arr_full.shape}, seg {seg_arr_full.shape}"
        )
    return img_sitk_full, img_arr_full, seg_arr_full


def build_cropped_analysis_inputs(
    img_sitk_full: sitk.Image,
    img_arr_full: np.ndarray,
    seg_arr_full: np.ndarray,
    labels: list[int],
    margin_mm: float,
) -> tuple[sitk.Image, np.ndarray, np.ndarray, np.ndarray, sitk.Image]:
    """Build ROI masks and return cropped image, arrays, and analysis mask image."""
    spacing_xyz = img_sitk_full.GetSpacing()  # SimpleITK returns x,y,z
    spacing_zyx = tuple(reversed(spacing_xyz))

    roi_mask_full = np.isin(seg_arr_full, labels)
    if not np.any(roi_mask_full):
        raise ValueError(f"No voxels found for labels {labels}")

    if margin_mm > 0:
        analysis_mask_full = dilate_mask_mm(roi_mask_full, spacing_zyx, margin_mm)
    else:
        analysis_mask_full = roi_mask_full.copy()

    print("Full image shape (z,y,x):", img_arr_full.shape)
    print("ROI voxels:", int(roi_mask_full.sum()))
    print("Analysis mask voxels (dilated):", int(analysis_mask_full.sum()))
    print("Image spacing (x,y,z):", spacing_xyz)

    index_zyx, size_zyx = compute_crop_region(
        analysis_mask_full,
        img_arr_full.shape,
        pad_voxels=CROP_PAD_VOXELS,
    )
    print("Crop index (z,y,x):", index_zyx, " size:", size_zyx)

    img_sitk = crop_sitk(img_sitk_full, index_zyx, size_zyx)
    img_arr = crop_numpy(img_arr_full, index_zyx, size_zyx)
    roi_mask_arr = crop_numpy(roi_mask_full, index_zyx, size_zyx)
    analysis_mask_arr = crop_numpy(analysis_mask_full, index_zyx, size_zyx)
    mask_sitk = np_to_sitk_with_ref(analysis_mask_arr.astype(np.uint8), img_sitk)

    print("Cropped shape (z,y,x):", img_arr.shape)
    print("ROI voxels (cropped):", int(roi_mask_arr.sum()))
    print("Analysis mask voxels (cropped):", int(analysis_mask_arr.sum()))
    print("Image origin:", img_sitk.GetOrigin())
    return img_sitk, img_arr, roi_mask_arr, analysis_mask_arr, mask_sitk


def process_features_and_save(
    selected_features: list[str],
    img_arr: np.ndarray,
    img_sitk: sitk.Image,
    mask_sitk: sitk.Image,
    roi_mask_arr: np.ndarray,
    analysis_mask_arr: np.ndarray,
    radiomics_settings: dict,
    output_dir: Path,
    base: str,
    labels_token: str,
    save_raw: bool,
) -> list[Path]:
    """Compute selected features, save normalized maps, and optionally raw maps."""
    saved_paths: list[Path] = []
    for feature_name in selected_features:
        if feature_name == "intensity":
            map_arr = img_arr.astype(np.float32)
            map_key = "original_intensity"
        else:
            map_arr, map_key = compute_radiomics_map(
                feature_id=feature_name,
                image=img_sitk,
                mask=mask_sitk,
                settings=radiomics_settings,
            )

        norm_arr, norm_stats = normalize_inside_mask(
            map_arr,
            roi_mask_arr,
            output_mask=analysis_mask_arr,
            p_low=NORM_P_LOW,
            p_high=NORM_P_HIGH,
        )
        feature_saved_paths = save_feature_outputs(
            output_dir=output_dir,
            base=base,
            labels_token=labels_token,
            feature_name=feature_name,
            raw_arr=map_arr,
            norm_arr=norm_arr,
            analysis_mask_arr=analysis_mask_arr,
            reference_image=img_sitk,
            save_raw=save_raw,
        )
        saved_paths.extend(feature_saved_paths)

        if feature_name != "intensity":
            print(f"{feature_name} map key:", map_key)
            print(
                f"{feature_name} range in ROI:",
                float(map_arr[roi_mask_arr].min()),
                "->",
                float(map_arr[roi_mask_arr].max()),
            )
        if feature_name == "intensity":
            print("intensity normalization stats:", norm_stats)
        else:
            print(f"{feature_name} normalization stats:", norm_stats)
    return saved_paths


def save_mask_outputs(
    output_dir: Path,
    base: str,
    labels_token: str,
    roi_mask_arr: np.ndarray,
    analysis_mask_arr: np.ndarray,
    reference_image: sitk.Image,
) -> list[Path]:
    """Save ROI and analysis masks and return their output paths."""
    roi_path = output_dir / f"{base}_{labels_token}_roi_mask.nii.gz"
    analysis_path = output_dir / f"{base}_{labels_token}_analysis_mask.nii.gz"
    sitk.WriteImage(
        np_to_sitk_with_ref(roi_mask_arr.astype(np.uint8), reference_image), str(roi_path),
    )
    sitk.WriteImage(
        np_to_sitk_with_ref(analysis_mask_arr.astype(np.uint8), reference_image),
        str(analysis_path),
    )
    return [roi_path, analysis_path]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build and return the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute enhancement maps inside a segmentation ROI with configurable "
            "margin. Uses original image intensities (no masking) for accurate "
            "spatial filter responses near boundaries."
        )
    )
    parser.add_argument(
        "--image", type=Path, required=True,
        help="Path to the original CT volume (.nii.gz).",
    )
    parser.add_argument(
        "--segmentation", type=Path, required=True,
        help="Path to the segmentation volume (.nii.gz).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to outputs/<case_id>.",
    )
    parser.add_argument("--labels", type=int, nargs="+", default=DEFAULT_LABEL_IDS)
    parser.add_argument(
        "--margin-mm", type=float, default=DEFAULT_MARGIN_MM,
        help="Dilation margin around the segmentation mask (mm). 0 = tight mask only.",
    )
    parser.add_argument(
        "--features",
        nargs="+",
        default=list(FEATURE_NAMES),
        help=(
            "Feature maps to extract: sumentropy, intensity, rootmeansquared, "
            "gldm_glnu, glrlm_glnu."
        ),
    )
    parser.add_argument(
        "--bin-width",
        type=float,
        default=float(DEFAULT_RADIOMICS_SETTINGS["binWidth"]),
        help="PyRadiomics bin width.",
    )
    parser.add_argument(
        "--kernel-radius",
        type=int,
        default=int(DEFAULT_RADIOMICS_SETTINGS["kernelRadius"]),
        help="PyRadiomics voxel kernel radius.",
    )
    parser.add_argument(
        "--voxel-batch",
        type=int,
        default=int(DEFAULT_RADIOMICS_SETTINGS["voxelBatch"]),
        help=(
            "PyRadiomics voxel batch size for voxelBased features. "
            "Smaller values reduce RAM usage but may run slower. "
            "Use -1 to disable batching."
        ),
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Also save raw feature maps. By default only normalized (0-1) maps are saved.",
    )
    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the CLI pipeline for ROI-based segmentation enhancement maps."""
    args = build_parser().parse_args()
    if args.voxel_batch == 0 or args.voxel_batch < -1:
        raise ValueError("--voxel-batch must be -1 or a positive integer")
    labels = list(args.labels)
    selected_features = resolve_features(list(args.features))
    labels_token = "-".join(str(x) for x in labels)
    radiomics_settings = dict(DEFAULT_RADIOMICS_SETTINGS)
    radiomics_settings["binWidth"] = float(args.bin_width)
    radiomics_settings["kernelRadius"] = int(args.kernel_radius)
    radiomics_settings["voxelBatch"] = int(args.voxel_batch)

    image_path: Path = args.image
    seg_path: Path = args.segmentation
    case_id = strip_nii_suffix(image_path)
    output_dir: Path = args.output_dir or (DEFAULT_OUTPUT_ROOT / case_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Image:", image_path.resolve())
    print("Segmentation:", seg_path.resolve())
    print("Output dir:", output_dir.resolve())
    print("Label IDs:", labels)
    print("Margin:", args.margin_mm, "mm")
    print("Selected features:", selected_features)
    print("Radiomics settings:", radiomics_settings)
    print("Save raw maps:", bool(args.raw))
    validate_input_paths(image_path, seg_path)
    img_sitk_full, img_arr_full, seg_arr_full = load_full_volumes(image_path, seg_path)
    img_sitk, img_arr, roi_mask_arr, analysis_mask_arr, mask_sitk = build_cropped_analysis_inputs(
        img_sitk_full=img_sitk_full,
        img_arr_full=img_arr_full,
        seg_arr_full=seg_arr_full,
        labels=labels,
        margin_mm=args.margin_mm,
    )

    # Free full arrays after crop; everything below uses cropped data only.
    del img_arr_full, seg_arr_full

    if args.margin_mm > 0:
        base = f"{case_id}-margin-{args.margin_mm:g}mm"
    else:
        base = case_id
    saved_paths = process_features_and_save(
        selected_features=selected_features,
        img_arr=img_arr,
        img_sitk=img_sitk,
        mask_sitk=mask_sitk,
        roi_mask_arr=roi_mask_arr,
        analysis_mask_arr=analysis_mask_arr,
        radiomics_settings=radiomics_settings,
        output_dir=output_dir,
        base=base,
        labels_token=labels_token,
        save_raw=bool(args.raw),
    )
    saved_paths.extend(
        save_mask_outputs(
            output_dir=output_dir,
            base=base,
            labels_token=labels_token,
            roi_mask_arr=roi_mask_arr,
            analysis_mask_arr=analysis_mask_arr,
            reference_image=img_sitk,
        )
    )

    print("Saved:")
    for saved_path in saved_paths:
        print(" -", saved_path.resolve())


if __name__ == "__main__":
    main()
