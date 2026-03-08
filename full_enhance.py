from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_dilation, generate_binary_structure, uniform_filter
from radiomics import featureextractor, firstorder, glcm


DEFAULT_LABEL_IDS = [8, 9]  # adrenal glands in TotalSegmentator
DEFAULT_OUTPUT_DIR = Path("outputs/full_enhance")

DEFAULT_MARGIN_MM = 10.0
DEFAULT_LOG_SIGMAS = [1.0, 2.0, 3.0]
DEFAULT_ZSCORE_NEIGHBORHOOD_MM = 5.0

# Firstorder features (entropy) are histogram-based and cheap — fine binning
# and LoG multi-scale filtering are feasible.
DEFAULT_FIRSTORDER_SETTINGS = {
    "binWidth": 5,
    "kernelRadius": 2,
    "maskedKernel": False,
    "label": 1,
    "force2D": False,
}

# GLCM is O(Ng^2) per voxel per angle where Ng = HU_range / binWidth.
# Coarser binning (25 HU) keeps matrix size manageable and LoG is skipped
# because LoG + GLCM is largely redundant (LoG already captures scale) and
# multiplies memory usage by the number of sigma values.
DEFAULT_GLCM_SETTINGS = {
    "binWidth": 25,
    "kernelRadius": 2,
    "maskedKernel": True,
    "label": 1,
    "force2D": False,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def strip_nii_suffix(path: Path) -> str:
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return path.stem


def np_to_sitk_with_ref(arr: np.ndarray, reference: sitk.Image) -> sitk.Image:
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(reference)
    return out


def normalize_inside_mask(
    arr: np.ndarray,
    mask: np.ndarray,
    p_low: float = 1.0,
    p_high: float = 99.0,
) -> tuple[np.ndarray, dict]:
    out = np.zeros_like(arr, dtype=np.float32)
    vals = arr[mask]
    if vals.size == 0:
        return out, {"n_voxels": 0}

    lo = float(np.percentile(vals, p_low))
    hi = float(np.percentile(vals, p_high))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(vals.min())
        hi = float(vals.max())
    denom = hi - lo
    if denom <= 0:
        out[mask] = 1.0
        return out, {
            "n_voxels": int(vals.size),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "p_low": lo,
            "p_high": hi,
        }

    clipped = np.clip(arr, lo, hi)
    norm = (clipped - lo) / denom
    out[mask] = norm[mask].astype(np.float32)
    return out, {
        "n_voxels": int(vals.size),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "p_low": lo,
        "p_high": hi,
    }


def pick_homogeneity_feature() -> str:
    available = set(glcm.RadiomicsGLCM.getFeatureNames().keys())
    candidates = ["Idmn", "Idn", "Idm", "InverseVariance", "JointEnergy"]
    for name in candidates:
        if name in available:
            return name
    raise RuntimeError(
        f"No expected homogeneity-like GLCM feature found. Available: {sorted(available)}"
    )


# ---------------------------------------------------------------------------
# Mask & crop operations
# ---------------------------------------------------------------------------


def dilate_mask_mm(
    mask: np.ndarray,
    spacing_zyx: tuple[float, ...],
    margin_mm: float,
) -> np.ndarray:
    """Morphologically dilate a binary mask by approximately *margin_mm*."""
    min_spacing = min(spacing_zyx)
    iterations = max(1, int(np.ceil(margin_mm / min_spacing)))
    struct = generate_binary_structure(3, 1)
    return binary_dilation(mask, structure=struct, iterations=iterations).astype(np.bool_)


def compute_crop_region(
    mask_arr: np.ndarray,
    volume_shape: tuple[int, ...],
    pad_voxels: int = 3,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Bounding box of *mask_arr* plus *pad_voxels* padding.

    Returns ``(index_zyx, size_zyx)``.
    """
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
    """Crop a SimpleITK image (handles the z,y,x -> x,y,z index flip)."""
    return sitk.RegionOfInterest(image, list(reversed(size_zyx)), list(reversed(index_zyx)))


def crop_numpy(
    arr: np.ndarray,
    index_zyx: tuple[int, ...],
    size_zyx: tuple[int, ...],
) -> np.ndarray:
    slices = tuple(slice(index_zyx[i], index_zyx[i] + size_zyx[i]) for i in range(3))
    return arr[slices].copy()


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def image_type_from_key(key: str) -> str:
    """Extract the image-type prefix from a pyradiomics result key.

    ``log-sigma-1-0-mm-3D_firstorder_Entropy`` -> ``log-sigma-1-0-mm-3D``
    ``original_firstorder_Entropy``             -> ``original``
    """
    feature_classes = {
        "firstorder", "glcm", "glrlm", "glszm", "ngtdm", "gldm", "shape", "shape2D",
    }
    parts = key.split("_")
    for i, part in enumerate(parts):
        if part in feature_classes:
            return "_".join(parts[:i]) if i > 0 else "original"
    return key


def run_voxel_features(
    image: sitk.Image,
    mask: sitk.Image,
    feature_class: str,
    feature_name: str,
    settings: dict,
    log_sigmas: list[float],
) -> dict[str, sitk.Image]:
    """Voxel-based extraction with Original + LoG.  Returns all image results
    resampled onto the input image grid."""
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.disableAllFeatures()
    extractor.enableImageTypeByName("Original")
    if log_sigmas:
        extractor.enableImageTypeByName("LoG", customArgs={"sigma": log_sigmas})
    extractor.enableFeaturesByName(**{feature_class: [feature_name]})

    result = extractor.execute(image, mask, voxelBased=True)
    image_results: dict[str, sitk.Image] = {}
    for k, v in result.items():
        if not isinstance(v, sitk.Image):
            continue
        # Pyradiomics voxel maps may be trimmed by the kernel radius;
        # resample back onto the input grid so downstream sizes always match.
        if v.GetSize() != image.GetSize():
            v = sitk.Resample(v, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0.0)
        image_results[k] = v
    if not image_results:
        raise RuntimeError(f"No voxel image returned for {feature_class}.{feature_name}")
    return image_results


# ---------------------------------------------------------------------------
# Density z-score
# ---------------------------------------------------------------------------


def compute_density_zscore(
    arr: np.ndarray,
    mask: np.ndarray,
    spacing_zyx: tuple[float, ...],
    neighborhood_mm: float = 5.0,
) -> np.ndarray:
    """Per-voxel z-score of density relative to a local neighbourhood mean."""
    radius_voxels = tuple(max(1, int(np.ceil(neighborhood_mm / s))) for s in spacing_zyx)
    kernel_size = tuple(2 * r + 1 for r in radius_voxels)

    arr64 = arr.astype(np.float64)
    local_mean = uniform_filter(arr64, size=kernel_size)
    local_var = uniform_filter(arr64 ** 2, size=kernel_size) - local_mean ** 2
    local_var = np.maximum(local_var, 0.0)
    local_std = np.sqrt(local_var)
    local_std[local_std < 1.0] = 1.0

    zscore = np.zeros_like(arr, dtype=np.float32)
    zscore[mask] = ((arr[mask] - local_mean[mask]) / local_std[mask]).astype(np.float32)
    return zscore


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute enhancement maps on a full CT volume around a segmented adrenal ROI.",
    )
    parser.add_argument(
        "--image", type=Path, required=True,
        help="Path to the original full CT volume (.nii.gz).",
    )
    parser.add_argument(
        "--segmentation", type=Path, required=True,
        help="Path to TotalSegmentator segmentation (.nii.gz).",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--labels", type=int, nargs="+", default=DEFAULT_LABEL_IDS)
    parser.add_argument(
        "--margin-mm", type=float, default=DEFAULT_MARGIN_MM,
        help="Dilation margin around the segmentation (mm).",
    )
    parser.add_argument(
        "--log-sigmas", type=float, nargs="+", default=DEFAULT_LOG_SIGMAS,
        help="LoG filter sigma values (mm).",
    )
    parser.add_argument(
        "--zscore-neighborhood-mm", type=float, default=DEFAULT_ZSCORE_NEIGHBORHOOD_MM,
        help="Neighbourhood radius for density z-score (mm).",
    )
    parser.add_argument("--plot", action="store_true", help="Show quick QA figure.")
    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = build_parser().parse_args()
    labels = list(args.labels)
    labels_token = "-".join(str(x) for x in labels)

    image_path: Path = args.image
    seg_path: Path = args.segmentation
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Image:", image_path.resolve())
    print("Segmentation:", seg_path.resolve())
    print("Output dir:", output_dir.resolve())
    print("Label IDs:", labels)
    print("Margin:", args.margin_mm, "mm")
    print("LoG sigmas:", args.log_sigmas)
    print("Z-score neighbourhood:", args.zscore_neighborhood_mm, "mm")
    print("Firstorder settings:", DEFAULT_FIRSTORDER_SETTINGS)
    print("GLCM settings:", DEFAULT_GLCM_SETTINGS)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not seg_path.exists():
        raise FileNotFoundError(f"Segmentation not found: {seg_path}")

    # --- Load full volumes ------------------------------------------------

    img_sitk_full = sitk.ReadImage(str(image_path), sitk.sitkFloat32)
    seg_sitk_full = sitk.ReadImage(str(seg_path), sitk.sitkInt16)

    img_arr_full = sitk.GetArrayFromImage(img_sitk_full)
    seg_arr_full = sitk.GetArrayFromImage(seg_sitk_full)

    if img_arr_full.shape != seg_arr_full.shape:
        raise ValueError(
            f"Shape mismatch: image {img_arr_full.shape}, seg {seg_arr_full.shape}"
        )

    # --- Build ROI and dilated analysis mask (full volume) ----------------

    spacing_xyz = img_sitk_full.GetSpacing()  # sitk returns x,y,z
    spacing_zyx = tuple(reversed(spacing_xyz))

    roi_mask_full = np.isin(seg_arr_full, labels)
    if not np.any(roi_mask_full):
        raise ValueError(f"No voxels found for labels {labels}")

    analysis_mask_full = dilate_mask_mm(roi_mask_full, spacing_zyx, args.margin_mm)

    print("Full image shape (z,y,x):", img_arr_full.shape)
    print("ROI voxels:", int(roi_mask_full.sum()))
    print("Analysis mask voxels (dilated):", int(analysis_mask_full.sum()))
    print("Image spacing (x,y,z):", spacing_xyz)

    # --- Crop to analysis bbox (keeps real HU, no zeroing) ----------------

    index_zyx, size_zyx = compute_crop_region(
        analysis_mask_full, img_arr_full.shape, pad_voxels=3,
    )
    print("Crop index (z,y,x):", index_zyx, " size:", size_zyx)

    img_sitk = crop_sitk(img_sitk_full, index_zyx, size_zyx)
    img_arr = crop_numpy(img_arr_full, index_zyx, size_zyx)
    roi_mask_arr = crop_numpy(roi_mask_full, index_zyx, size_zyx)
    analysis_mask_arr = crop_numpy(analysis_mask_full, index_zyx, size_zyx)

    mask_sitk = np_to_sitk_with_ref(analysis_mask_arr.astype(np.uint8), img_sitk)

    print("Cropped shape (z,y,x):", img_arr.shape)
    print("Analysis mask voxels (cropped):", int(analysis_mask_arr.sum()))

    # --- Feature extraction -----------------------------------------------

    firstorder_available = set(firstorder.RadiomicsFirstOrder.getFeatureNames().keys())
    if "Entropy" not in firstorder_available:
        raise RuntimeError(
            f"Entropy not available: {sorted(firstorder_available)}"
        )
    homogeneity_feature = pick_homogeneity_feature()
    print("Selected firstorder feature: Entropy")
    print("Selected GLCM feature:", homogeneity_feature)

    print("\nRunning voxel-based entropy (Original + LoG) ...")
    entropy_maps = run_voxel_features(
        img_sitk, mask_sitk, "firstorder", "Entropy",
        DEFAULT_FIRSTORDER_SETTINGS, args.log_sigmas,
    )
    print("  keys:", list(entropy_maps.keys()))

    print("Running voxel-based", homogeneity_feature, "(Original only) ...")
    hom_maps = run_voxel_features(
        img_sitk, mask_sitk, "glcm", homogeneity_feature,
        DEFAULT_GLCM_SETTINGS, log_sigmas=[],
    )
    print("  keys:", list(hom_maps.keys()))

    # --- Density z-score --------------------------------------------------

    density_arr = img_arr.astype(np.float32)
    zscore_arr = compute_density_zscore(
        density_arr, analysis_mask_arr, spacing_zyx, args.zscore_neighborhood_mm,
    )
    low_density_arr = np.clip(-zscore_arr, 0, None)

    # --- Normalize & save -------------------------------------------------

    base = strip_nii_suffix(image_path)
    saved: list[Path] = []

    def save_map(arr: np.ndarray, tag: str) -> np.ndarray:
        safe = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        raw_p = output_dir / f"{base}_labels-{labels_token}_{tag}_raw.nii.gz"
        sitk.WriteImage(np_to_sitk_with_ref(safe, img_sitk), str(raw_p))
        saved.append(raw_p)

        norm, stats = normalize_inside_mask(safe, analysis_mask_arr, p_low=0.5, p_high=99.5)
        norm_p = output_dir / f"{base}_labels-{labels_token}_{tag}_norm01.nii.gz"
        sitk.WriteImage(np_to_sitk_with_ref(norm, img_sitk), str(norm_p))
        saved.append(norm_p)

        print(f"  {tag}: {stats}")
        return norm

    print("\nNormalization stats:")

    entropy_norms: dict[str, np.ndarray] = {}
    for key, sitk_img in entropy_maps.items():
        itype = image_type_from_key(key)
        arr = sitk.GetArrayFromImage(sitk_img).astype(np.float32)
        entropy_norms[itype] = save_map(arr, f"entropy_{itype}")

    hom_norms: dict[str, np.ndarray] = {}
    for key, sitk_img in hom_maps.items():
        itype = image_type_from_key(key)
        arr = sitk.GetArrayFromImage(sitk_img).astype(np.float32)
        hom_norms[itype] = save_map(arr, f"homogeneity_{itype}")

    density_norm = save_map(density_arr, "density")
    save_map(zscore_arr, "density_zscore")
    low_density_norm = save_map(low_density_arr, "low_density_highlight")

    # Save masks for reference.
    roi_p = output_dir / f"{base}_labels-{labels_token}_roi_mask.nii.gz"
    ana_p = output_dir / f"{base}_labels-{labels_token}_analysis_mask.nii.gz"
    sitk.WriteImage(
        np_to_sitk_with_ref(roi_mask_arr.astype(np.uint8), img_sitk), str(roi_p),
    )
    sitk.WriteImage(
        np_to_sitk_with_ref(analysis_mask_arr.astype(np.uint8), img_sitk), str(ana_p),
    )
    saved.extend([roi_p, ana_p])

    print("\nSaved:")
    for p in saved:
        print(" -", p.resolve())

    # --- QA plot ----------------------------------------------------------

    if args.plot:
        z = img_arr.shape[0] // 2

        entropy_plot = entropy_norms.get("original", next(iter(entropy_norms.values())))
        hom_plot = hom_norms.get("original", next(iter(hom_norms.values())))

        fig, axes = plt.subplots(1, 5, figsize=(24, 5))

        axes[0].imshow(img_arr[z], cmap="gray")
        axes[0].imshow(roi_mask_arr[z].astype(float), cmap="Reds", alpha=0.25)
        margin_only = analysis_mask_arr[z] & ~roi_mask_arr[z]
        axes[0].imshow(
            np.ma.masked_where(~margin_only, margin_only.astype(float)),
            cmap="Blues", alpha=0.2,
        )
        axes[0].set_title("ROI (red) + margin (blue)")
        axes[0].axis("off")

        axes[1].imshow(img_arr[z], cmap="gray")
        axes[1].imshow(
            np.ma.masked_where(~analysis_mask_arr[z], entropy_plot[z]),
            cmap="inferno", alpha=0.55,
        )
        axes[1].set_title("Entropy (original)")
        axes[1].axis("off")

        axes[2].imshow(img_arr[z], cmap="gray")
        axes[2].imshow(
            np.ma.masked_where(~analysis_mask_arr[z], hom_plot[z]),
            cmap="viridis", alpha=0.55,
        )
        axes[2].set_title(f"{homogeneity_feature} (original)")
        axes[2].axis("off")

        axes[3].imshow(img_arr[z], cmap="gray")
        axes[3].imshow(
            np.ma.masked_where(~analysis_mask_arr[z], density_norm[z]),
            cmap="magma", alpha=0.55,
        )
        axes[3].set_title("Density")
        axes[3].axis("off")

        axes[4].imshow(img_arr[z], cmap="gray")
        axes[4].imshow(
            np.ma.masked_where(~analysis_mask_arr[z], low_density_norm[z]),
            cmap="cool", alpha=0.6,
        )
        axes[4].set_title("Low-density highlight")
        axes[4].axis("off")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
