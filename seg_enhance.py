from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from radiomics import featureextractor, firstorder, glcm


#DEFAULT_LABEL_IDS = [8, 9]  # adrenal glands in TotalSegmentator
DEFAULT_LABEL_IDS = [5]  # liver
DEFAULT_CASE_PREFIX = "BDMAP_00001123"
DEFAULT_CROPS_DIR = Path("outputs/label_crops")
DEFAULT_OUTPUT_DIR = Path("outputs/label_enhance")
FEATURE_NAMES = (
    "entropy",
    "homogeneity",
    "density",
    "log",
    "gradient",
    "localcontrast",
)

# Voxel-based texture settings tuned for small adrenal ROI.
DEFAULT_RADIOMICS_SETTINGS = {
    "binWidth": 10,
    "kernelRadius": 1,
    "maskedKernel": True,
    "label": 1,
    "force2D": False,
}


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
    # Prefer IDMN/IDM-like features as homogeneity proxies.
    candidates = ["Idmn", "Idn", "Idm", "InverseVariance", "JointEnergy"]
    for name in candidates:
        if name in available:
            return name
    raise RuntimeError(
        f"No expected homogeneity-like GLCM feature found. Available: {sorted(available)}"
    )


def resolve_features(features: list[str]) -> list[str]:
    resolved: list[str] = []
    for name in features:
        normalized = name.lower()
        if normalized not in FEATURE_NAMES:
            allowed = ", ".join(FEATURE_NAMES)
            raise ValueError(f"Unsupported feature '{name}'. Allowed values: {allowed}")
        if normalized not in resolved:
            resolved.append(normalized)
    return resolved


def run_voxel_feature(
    image: sitk.Image,
    mask: sitk.Image,
    feature_class: str,
    feature_name: str,
    settings: dict,
) -> tuple[str, sitk.Image]:
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.disableAllFeatures()
    extractor.enableImageTypeByName("Original")
    #extractor.enableImageTypeByName("LoG", customArgs={"sigma": [1.0, 2.0, 3.0]})
    #extractor.enableImageTypeByName("Wavelet")
    extractor.enableFeaturesByName(**{feature_class: [feature_name]})

    result = extractor.execute(image, mask, voxelBased=True)
    image_results = {k: v for k, v in result.items() if isinstance(v, sitk.Image)}
    if not image_results:
        raise RuntimeError(f"No voxel image returned for {feature_class}.{feature_name}")

    # Usually only one image result exists; fallback to first image if key format differs.
    key = next(iter(image_results.keys()))
    return key, image_results[key]


def compute_log_abs_max(
    image: sitk.Image,
    sigmas: list[float],
) -> np.ndarray:
    if not sigmas:
        raise ValueError("At least one LoG sigma must be provided.")
    responses: list[np.ndarray] = []
    for sigma in sigmas:
        if sigma <= 0:
            raise ValueError(f"LoG sigma must be positive, got {sigma}")
        # LoG is signed; abs response is usually better for human visibility.
        log_img = sitk.LaplacianRecursiveGaussian(image, sigma=float(sigma))
        responses.append(np.abs(sitk.GetArrayFromImage(log_img).astype(np.float32)))
    stacked = np.stack(responses, axis=0)
    return stacked.max(axis=0).astype(np.float32)


def compute_gradient_magnitude(image: sitk.Image) -> np.ndarray:
    grad_img = sitk.GradientMagnitude(image)
    return sitk.GetArrayFromImage(grad_img).astype(np.float32)


def compute_local_contrast_abs(image: sitk.Image, sigma: float) -> np.ndarray:
    if sigma <= 0:
        raise ValueError(f"Local contrast sigma must be positive, got {sigma}")
    smooth = sitk.SmoothingRecursiveGaussian(image, sigma=float(sigma))
    arr = sitk.GetArrayFromImage(image).astype(np.float32)
    smooth_arr = sitk.GetArrayFromImage(smooth).astype(np.float32)
    return np.abs(arr - smooth_arr).astype(np.float32)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute enhancement maps inside segmentation ROI. "
            "Includes radiomics maps (entropy/homogeneity) and "
            "visibility-oriented maps (density/log/gradient/localcontrast)."
        )
    )
    parser.add_argument("--case-prefix", default=DEFAULT_CASE_PREFIX)
    parser.add_argument("--crops-dir", type=Path, default=DEFAULT_CROPS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--labels", type=int, nargs="+", default=DEFAULT_LABEL_IDS)
    parser.add_argument(
        "--features",
        nargs="+",
        default=list(FEATURE_NAMES),
        help=(
            "Feature maps to extract: entropy, homogeneity, density, "
            "log, gradient, localcontrast."
        ),
    )
    parser.add_argument(
        "--bin-width",
        type=float,
        default=float(DEFAULT_RADIOMICS_SETTINGS["binWidth"]),
        help="PyRadiomics bin width (smaller values may improve subtle lesion visibility).",
    )
    parser.add_argument(
        "--kernel-radius",
        type=int,
        default=int(DEFAULT_RADIOMICS_SETTINGS["kernelRadius"]),
        help="PyRadiomics voxel kernel radius (smaller values preserve tiny lesions).",
    )
    parser.add_argument(
        "--log-sigmas",
        type=float,
        nargs="+",
        default=[0.8, 1.2, 1.6],
        help="LoG sigmas (mm). Uses max absolute response across scales.",
    )
    parser.add_argument(
        "--local-contrast-sigma",
        type=float,
        default=1.2,
        help="Gaussian sigma (mm) for local contrast map: abs(I - Gaussian(I)).",
    )
    parser.add_argument(
        "--preview-z-mm",
        type=float,
        default=None,
        help=(
            "Physical Z coordinate in mm for preview slice. "
            "Nearest available axial slice is used."
        ),
    )
    parser.add_argument("--plot", action="store_true", help="Show quick QA figure.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    labels = list(args.labels)
    selected_features = resolve_features(list(args.features))
    labels_token = "-".join(str(x) for x in labels)
    radiomics_settings = dict(DEFAULT_RADIOMICS_SETTINGS)
    radiomics_settings["binWidth"] = float(args.bin_width)
    radiomics_settings["kernelRadius"] = int(args.kernel_radius)

    masked_crop_path = args.crops_dir / f"{args.case_prefix}_labels-{labels_token}_masked_crop.nii.gz"
    seg_crop_path = args.crops_dir / f"{args.case_prefix}_labels-{labels_token}_seg_crop.nii.gz"
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Masked crop:", masked_crop_path.resolve())
    print("Seg crop:", seg_crop_path.resolve())
    print("Output dir:", output_dir.resolve())
    print("Label IDs:", labels)
    print("Selected features:", selected_features)
    print("Radiomics settings:", radiomics_settings)
    if "log" in selected_features:
        print("LoG sigmas (mm):", [float(x) for x in args.log_sigmas])
    if "localcontrast" in selected_features:
        print("Local contrast sigma (mm):", float(args.local_contrast_sigma))

    if not masked_crop_path.exists():
        raise FileNotFoundError(f"Masked crop not found: {masked_crop_path}")
    if not seg_crop_path.exists():
        raise FileNotFoundError(f"Seg crop not found: {seg_crop_path}")

    img_sitk = sitk.ReadImage(str(masked_crop_path), sitk.sitkFloat32)
    seg_sitk = sitk.ReadImage(str(seg_crop_path), sitk.sitkInt16)

    img_arr = sitk.GetArrayFromImage(img_sitk)  # z,y,x
    seg_arr = sitk.GetArrayFromImage(seg_sitk)

    if img_arr.shape != seg_arr.shape:
        raise ValueError(f"Shape mismatch: image {img_arr.shape}, seg {seg_arr.shape}")

    roi_mask_arr = np.isin(seg_arr, labels)
    if not np.any(roi_mask_arr):
        raise ValueError(f"No voxels found for labels {labels}")

    mask_sitk = np_to_sitk_with_ref(roi_mask_arr.astype(np.uint8), seg_sitk)

    print("Image shape (z,y,x):", img_arr.shape)
    print("ROI voxels:", int(roi_mask_arr.sum()))
    print("Image spacing:", img_sitk.GetSpacing())
    print("Image origin:", img_sitk.GetOrigin())

    raw_maps: dict[str, np.ndarray] = {}
    norm_maps: dict[str, np.ndarray] = {}
    norm_stats: dict[str, dict] = {}
    homogeneity_feature: str | None = None

    if "entropy" in selected_features:
        firstorder_available = set(firstorder.RadiomicsFirstOrder.getFeatureNames().keys())
        if "Entropy" not in firstorder_available:
            raise RuntimeError(
                f"Entropy not available in firstorder features: {sorted(firstorder_available)}"
            )
        print("Selected firstorder feature:", "Entropy")
        entropy_key, entropy_img = run_voxel_feature(
            image=img_sitk,
            mask=mask_sitk,
            feature_class="firstorder",
            feature_name="Entropy",
            settings=radiomics_settings,
        )
        entropy_arr = sitk.GetArrayFromImage(entropy_img).astype(np.float32)
        raw_maps["entropy"] = entropy_arr
        norm_maps["entropy"], norm_stats["entropy"] = normalize_inside_mask(
            entropy_arr, roi_mask_arr, p_low=0.5, p_high=99.5
        )
        print("Entropy map key:", entropy_key)
        print(
            "Entropy range in ROI:",
            float(entropy_arr[roi_mask_arr].min()),
            "->",
            float(entropy_arr[roi_mask_arr].max()),
        )
        print("Entropy normalization stats:", norm_stats["entropy"])

    if "homogeneity" in selected_features:
        homogeneity_feature = pick_homogeneity_feature()
        print("Selected GLCM homogeneity-like feature:", homogeneity_feature)
        hom_key, hom_img = run_voxel_feature(
            image=img_sitk,
            mask=mask_sitk,
            feature_class="glcm",
            feature_name=homogeneity_feature,
            settings=radiomics_settings,
        )
        hom_arr = sitk.GetArrayFromImage(hom_img).astype(np.float32)
        raw_maps["homogeneity"] = hom_arr
        norm_maps["homogeneity"], norm_stats["homogeneity"] = normalize_inside_mask(
            hom_arr, roi_mask_arr, p_low=0.5, p_high=99.5
        )
        print("Homogeneity map key:", hom_key)
        print(
            "Homogeneity range in ROI:",
            float(hom_arr[roi_mask_arr].min()),
            "->",
            float(hom_arr[roi_mask_arr].max()),
        )
        print("Homogeneity normalization stats:", norm_stats["homogeneity"])

    if "density" in selected_features:
        # "Density" map is based on original HU values in the masked crop.
        density_arr = img_arr.astype(np.float32)
        raw_maps["density"] = density_arr
        norm_maps["density"], norm_stats["density"] = normalize_inside_mask(
            density_arr, roi_mask_arr, p_low=0.5, p_high=99.5
        )
        print("Density normalization stats:", norm_stats["density"])

    if "log" in selected_features:
        log_arr = compute_log_abs_max(img_sitk, [float(x) for x in args.log_sigmas])
        raw_maps["log"] = log_arr
        norm_maps["log"], norm_stats["log"] = normalize_inside_mask(
            log_arr, roi_mask_arr, p_low=0.5, p_high=99.5
        )
        print("LoG normalization stats:", norm_stats["log"])

    if "gradient" in selected_features:
        grad_arr = compute_gradient_magnitude(img_sitk)
        raw_maps["gradient"] = grad_arr
        norm_maps["gradient"], norm_stats["gradient"] = normalize_inside_mask(
            grad_arr, roi_mask_arr, p_low=0.5, p_high=99.5
        )
        print("Gradient normalization stats:", norm_stats["gradient"])

    if "localcontrast" in selected_features:
        local_arr = compute_local_contrast_abs(img_sitk, float(args.local_contrast_sigma))
        raw_maps["localcontrast"] = local_arr
        norm_maps["localcontrast"], norm_stats["localcontrast"] = normalize_inside_mask(
            local_arr, roi_mask_arr, p_low=0.5, p_high=99.5
        )
        print("Local contrast normalization stats:", norm_stats["localcontrast"])

    base = strip_nii_suffix(masked_crop_path)

    saved_paths: list[Path] = []
    for feature_name in selected_features:
        raw_path = output_dir / f"{base}_{labels_token}_{feature_name}_raw.nii.gz"
        norm_path = output_dir / f"{base}_{labels_token}_{feature_name}_norm01.nii.gz"
        sitk.WriteImage(np_to_sitk_with_ref(raw_maps[feature_name], img_sitk), str(raw_path))
        sitk.WriteImage(np_to_sitk_with_ref(norm_maps[feature_name], img_sitk), str(norm_path))
        saved_paths.extend([raw_path, norm_path])

    print("Saved:")
    for saved_path in saved_paths:
        print(" -", saved_path.resolve())

    if args.plot:
        z_positions_mm = np.array(
            [
                img_sitk.TransformIndexToPhysicalPoint((0, 0, int(k)))[2]
                for k in range(img_arr.shape[0])
            ],
            dtype=np.float32,
        )
        if args.preview_z_mm is None:
            z = img_arr.shape[0] // 2
            requested_z_mm = float(z_positions_mm[z])
        else:
            requested_z_mm = float(args.preview_z_mm)
            z = int(np.argmin(np.abs(z_positions_mm - requested_z_mm)))
        selected_z_mm = float(z_positions_mm[z])
        print(
            "Preview slice:",
            {
                "requested_z_mm": requested_z_mm,
                "selected_index": z,
                "selected_z_mm": selected_z_mm,
            },
        )

        n_panels = 1 + len(selected_features)
        # Use a grid layout so each panel stays readable when many features are shown.
        max_cols = 3
        ncols = min(max_cols, n_panels)
        nrows = int(np.ceil(n_panels / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.8 * nrows))
        axes = np.atleast_1d(axes).ravel()

        axes[0].imshow(img_arr[z], cmap="gray")
        axes[0].imshow(roi_mask_arr[z], cmap="Reds", alpha=0.25)
        axes[0].set_title("Masked crop + ROI")
        axes[0].axis("off")

        cmap_by_feature = {
            "entropy": "inferno",
            "homogeneity": "viridis",
            "density": "magma",
            "log": "cividis",
            "gradient": "plasma",
            "localcontrast": "turbo",
        }
        title_by_feature = {
            "entropy": "Entropy heatmap (norm)",
            "homogeneity": "Homogeneity heatmap (norm)",
            "density": "Density heatmap (norm)",
            "log": "LoG abs-max heatmap (norm)",
            "gradient": "Gradient magnitude heatmap (norm)",
            "localcontrast": "Local contrast heatmap (norm)",
        }
        for idx, feature_name in enumerate(selected_features, start=1):
            axes[idx].imshow(img_arr[z], cmap="gray")
            axes[idx].imshow(
                norm_maps[feature_name][z],
                cmap=cmap_by_feature[feature_name],
                alpha=0.55,
            )
            if feature_name == "homogeneity" and homogeneity_feature is not None:
                title = f"{homogeneity_feature} heatmap (norm)"
            else:
                title = title_by_feature[feature_name]
            axes[idx].set_title(title)
            axes[idx].axis("off")

        # Hide any unused axes in the grid.
        for ax in axes[n_panels:]:
            ax.axis("off")

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
