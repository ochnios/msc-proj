"""Local contrast evaluation inside adrenal ROI."""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk


STD_DDOF = 0  # Population std for ROI summary; switch to 1 if sample std is preferred.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def validate_input_paths(paths: list[Path]) -> None:
    """Ensure that all required input files exist."""
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")


def read_image(path: Path, pixel_id: int) -> sitk.Image:
    """Read a NIfTI image using the requested SimpleITK pixel type."""
    return sitk.ReadImage(str(path), pixel_id)


def geometry_signature(image: sitk.Image) -> dict:
    """Return geometry fields used for strict validation."""
    return {
        "size": image.GetSize(),
        "spacing": image.GetSpacing(),
        "origin": image.GetOrigin(),
        "direction": image.GetDirection(),
    }


def direction_matrix(image: sitk.Image) -> np.ndarray:
    """Return image direction as a 3x3 matrix."""
    return np.array(image.GetDirection(), dtype=np.float64).reshape(3, 3)


def validate_same_geometry(reference: sitk.Image, other: sitk.Image, label: str) -> None:
    """Require identical geometry between the reference image and another image."""
    ref_geometry = geometry_signature(reference)
    other_geometry = geometry_signature(other)
    for key in ("size", "spacing", "origin", "direction"):
        if ref_geometry[key] != other_geometry[key]:
            raise ValueError(
                f"Geometry mismatch for {label}: {key} differs. "
                f"reference={ref_geometry[key]}, {label}={other_geometry[key]}"
            )


def reorient_mask_to_reference_axes(mask: sitk.Image, reference: sitk.Image, label: str) -> sitk.Image:
    """Flip mask axes to match the reference direction without interpolation."""
    mask_direction = direction_matrix(mask)
    ref_direction = direction_matrix(reference)
    if np.array_equal(mask_direction, ref_direction):
        return mask

    flip_axes_xyz: list[bool] = []
    for axis in range(3):
        mask_col = mask_direction[:, axis]
        ref_col = ref_direction[:, axis]
        if np.array_equal(mask_col, ref_col):
            flip_axes_xyz.append(False)
            continue
        if np.array_equal(mask_col, -ref_col):
            flip_axes_xyz.append(True)
            continue
        raise ValueError(
            f"Geometry mismatch for {label}: direction differs in a way that cannot "
            "be corrected by axis flips without resampling. "
            f"reference={reference.GetDirection()}, {label}={mask.GetDirection()}"
        )

    if not any(flip_axes_xyz):
        return mask

    mask_arr = sitk.GetArrayFromImage(mask)
    numpy_axes = {0: 2, 1: 1, 2: 0}
    for axis_xyz, should_flip in enumerate(flip_axes_xyz):
        if should_flip:
            mask_arr = np.flip(mask_arr, axis=numpy_axes[axis_xyz])

    start_index = [
        mask.GetSize()[axis] - 1 if flip_axes_xyz[axis] else 0
        for axis in range(3)
    ]
    new_origin = mask.TransformIndexToPhysicalPoint(start_index)
    reoriented = sitk.GetImageFromArray(mask_arr)
    reoriented.SetSpacing(mask.GetSpacing())
    reoriented.SetOrigin(new_origin)
    reoriented.SetDirection(reference.GetDirection())
    print(
        f"WARNING: Reorienting {label} by axis flips without resampling (x,y,z):",
        tuple(flip_axes_xyz),
    )
    return reoriented


def align_mask_to_reference_grid(mask: sitk.Image, reference: sitk.Image, label: str) -> sitk.Image:
    """Place a mask on the reference grid without interpolation."""
    if geometry_signature(mask) == geometry_signature(reference):
        return mask

    if mask.GetSpacing() != reference.GetSpacing():
        raise ValueError(
            f"Geometry mismatch for {label}: spacing differs. "
            f"reference={reference.GetSpacing()}, {label}={mask.GetSpacing()}"
        )
    if mask.GetDirection() != reference.GetDirection():
        raise ValueError(
            f"Geometry mismatch for {label}: direction differs. "
            f"reference={reference.GetDirection()}, {label}={mask.GetDirection()}"
        )

    dest_index = reference.TransformPhysicalPointToContinuousIndex(mask.GetOrigin())
    rounded_index = tuple(int(round(x)) for x in dest_index)
    if any(abs(dest_index[i] - rounded_index[i]) > 1e-4 for i in range(3)):
        raise ValueError(
            f"{label} origin is not aligned to the reference voxel grid. "
            f"continuous_index={dest_index}"
        )

    mask_size = mask.GetSize()
    ref_size = reference.GetSize()
    if any(
        rounded_index[i] < 0 or rounded_index[i] + mask_size[i] > ref_size[i]
        for i in range(3)
    ):
        raise ValueError(
            f"{label} cannot be placed inside the reference grid. "
            f"mask_size={mask_size}, reference_size={ref_size}, "
            f"destination_index={rounded_index}"
        )

    aligned = sitk.Image(ref_size, mask.GetPixelID())
    aligned.CopyInformation(reference)
    aligned = sitk.Paste(
        destinationImage=aligned,
        sourceImage=mask,
        sourceSize=mask_size,
        sourceIndex=[0, 0, 0],
        destinationIndex=list(rounded_index),
    )
    print(
        f"WARNING: Placing {label} onto the reference grid without resampling at index:",
        rounded_index,
    )
    return aligned


def validate_binary_mask(mask_arr: np.ndarray, label: str) -> None:
    """Ensure a mask contains only binary values 0 and 1."""
    unique_values = np.unique(mask_arr)
    if not np.isin(unique_values, [0, 1]).all():
        raise ValueError(
            f"{label} must be binary (0/1). Found values: {unique_values.tolist()}"
        )


def load_inputs(
    hu_path: Path,
    feature_path: Path,
    adrenal_mask_path: Path,
    candidate_roi_path: Path,
) -> tuple[sitk.Image, sitk.Image, np.ndarray, np.ndarray]:
    """Load all inputs, validate geometry, and return arrays for masks."""
    validate_input_paths([hu_path, feature_path, adrenal_mask_path, candidate_roi_path])

    hu_image = read_image(hu_path, sitk.sitkFloat32)
    feature_image = read_image(feature_path, sitk.sitkFloat32)
    adrenal_mask_image = read_image(adrenal_mask_path, sitk.sitkUInt8)
    candidate_roi_image = read_image(candidate_roi_path, sitk.sitkUInt8)

    validate_same_geometry(hu_image, feature_image, "feature map")
    validate_same_geometry(hu_image, adrenal_mask_image, "adrenal mask")
    candidate_roi_image = reorient_mask_to_reference_axes(
        mask=candidate_roi_image,
        reference=hu_image,
        label="candidate ROI",
    )
    candidate_roi_image = align_mask_to_reference_grid(
        mask=candidate_roi_image,
        reference=hu_image,
        label="candidate ROI",
    )

    adrenal_mask_arr = sitk.GetArrayFromImage(adrenal_mask_image)
    candidate_roi_arr = sitk.GetArrayFromImage(candidate_roi_image)
    validate_binary_mask(adrenal_mask_arr, "Adrenal mask")
    validate_binary_mask(candidate_roi_arr, "Candidate ROI")
    return hu_image, feature_image, adrenal_mask_arr.astype(bool), candidate_roi_arr.astype(bool)


def build_fg_bg_masks(
    adrenal_mask_arr: np.ndarray,
    candidate_roi_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build foreground and background masks and validate mask relations."""
    if not np.any(candidate_roi_arr):
        raise ValueError("Candidate ROI cannot be empty.")
    if np.any(candidate_roi_arr & ~adrenal_mask_arr):
        raise ValueError("Candidate ROI must be a subset of the adrenal mask.")

    background_mask_arr = adrenal_mask_arr & ~candidate_roi_arr
    if not np.any(background_mask_arr):
        raise ValueError("Background (adrenal mask minus candidate ROI) cannot be empty.")

    return candidate_roi_arr, background_mask_arr


def extract_masked_values(
    image: sitk.Image,
    fg_mask_arr: np.ndarray,
    bg_mask_arr: np.ndarray,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract finite foreground and background voxel values from an image."""
    image_arr = sitk.GetArrayFromImage(image).astype(np.float64)
    fg_values = image_arr[fg_mask_arr]
    bg_values = image_arr[bg_mask_arr]
    if not np.isfinite(fg_values).all() or not np.isfinite(bg_values).all():
        raise ValueError(f"{label} contains non-finite values inside the analysis masks.")
    return fg_values, bg_values


def compute_classic_cnr(
    fg_values: np.ndarray,
    bg_values: np.ndarray,
    label: str,
) -> dict:
    """Compute CNR from the mean difference and both ROI standard deviations."""
    mean_fg = float(np.mean(fg_values))
    mean_bg = float(np.mean(bg_values))
    std_fg = float(np.std(fg_values, ddof=STD_DDOF))
    std_bg = float(np.std(bg_values, ddof=STD_DDOF))
    denominator = float(np.hypot(std_fg, std_bg))
    if denominator == 0.0:
        raise ValueError(f"Foreground and background std are zero for {label}; CNR is undefined.")

    signed_mean_difference = mean_fg - mean_bg
    cnr = abs(signed_mean_difference) / denominator
    return {
        "mean_fg": mean_fg,
        "mean_bg": mean_bg,
        "std_bg": std_bg,
        "signed_mean_difference": signed_mean_difference,
        "cnr": float(cnr),
    }


def compute_robust_cnr(
    fg_values: np.ndarray,
    bg_values: np.ndarray,
    label: str,
) -> dict:
    """Compute rCNR from the median difference and both ROI IQR-based scales."""
    median_fg = float(np.median(fg_values))
    median_bg = float(np.median(bg_values))
    q1_fg, q3_fg = np.percentile(fg_values, [25.0, 75.0])
    q1_bg, q3_bg = np.percentile(bg_values, [25.0, 75.0])
    iqr_fg = float(q3_fg - q1_fg)
    iqr_bg = float(q3_bg - q1_bg)
    denominator = float(np.hypot(iqr_fg / 1.349, iqr_bg / 1.349))
    if denominator == 0.0:
        raise ValueError(f"Foreground and background IQR are zero for {label}; rCNR is undefined.")

    signed_median_difference = median_fg - median_bg
    rcnr = abs(signed_median_difference) / denominator
    return {
        "median_fg": median_fg,
        "median_bg": median_bg,
        "iqr_bg": iqr_bg,
        "signed_median_difference": signed_median_difference,
        "rcnr": float(rcnr),
    }


def build_results_row(
    hu_classic: dict,
    feature_classic: dict,
    hu_robust: dict,
    feature_robust: dict,
    foreground_voxels: int,
    background_voxels: int,
) -> dict[str, float | int]:
    """Build a flat result row for console output or CSV export."""
    delta_cnr = feature_classic["cnr"] - hu_classic["cnr"]
    delta_rcnr = feature_robust["rcnr"] - hu_robust["rcnr"]
    # Order is important here for correct CSV output
    return {
        "mean_fg_hu": hu_classic["mean_fg"],
        "mean_bg_hu": hu_classic["mean_bg"],
        "std_bg_hu": hu_classic["std_bg"],
        "cnr_hu": hu_classic["cnr"],
        "signed_mean_difference_hu": hu_classic["signed_mean_difference"],
        "mean_fg_feature": feature_classic["mean_fg"],
        "mean_bg_feature": feature_classic["mean_bg"],
        "std_bg_feature": feature_classic["std_bg"],
        "cnr_feature": feature_classic["cnr"],
        "signed_mean_difference_feature": feature_classic["signed_mean_difference"],
        "median_fg_hu": hu_robust["median_fg"],
        "median_bg_hu": hu_robust["median_bg"],
        "iqr_bg_hu": hu_robust["iqr_bg"],
        "rcnr_hu": hu_robust["rcnr"],
        "signed_median_difference_hu": hu_robust["signed_median_difference"],
        "median_fg_feature": feature_robust["median_fg"],
        "median_bg_feature": feature_robust["median_bg"],
        "iqr_bg_feature": feature_robust["iqr_bg"],
        "rcnr_feature": feature_robust["rcnr"],
        "signed_median_difference_feature": feature_robust["signed_median_difference"],
        "foreground_voxels": foreground_voxels,
        "background_voxels": background_voxels,
        "delta_cnr": float(delta_cnr),
        "delta_rcnr": float(delta_rcnr),
    }


def print_results(results_row: dict[str, float | int]) -> None:
    """Print computed metrics to stdout."""
    print("Results:")
    for key, value in results_row.items():
        print(f"{key}: {value}")

def print_results_csv_row(results_row: dict[str, float | int]) -> None:
    """Print one comma-separated metrics row for pipeline consumption."""
    print(",".join(str(value) for value in results_row.values()))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build and return the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute classic and robust local contrast metrics inside an adrenal ROI "
            "using a suspicious candidate ROI as foreground."
        )
    )
    parser.add_argument(
        "--hu-image",
        type=Path,
        required=True,
        help="Path to the HU image cropped to the adrenal ROI.",
    )
    parser.add_argument(
        "--feature-map",
        type=Path,
        required=True,
        help="Path to the raw radiomic feature map on the same grid as the HU image.",
    )
    parser.add_argument(
        "--adrenal-mask",
        type=Path,
        required=True,
        help="Path to the binary adrenal mask.",
    )
    parser.add_argument(
        "--candidate-roi",
        type=Path,
        required=True,
        help="Path to the binary suspicious candidate ROI mask. It may be pasted onto the reference grid without resampling.",
    )
    parser.add_argument(
        "--csv-output",
        action="store_true",
        help="Also print one comma-separated metrics row for pipeline consumption.",
    )
    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the CLI pipeline for local contrast evaluation."""
    args = build_parser().parse_args()
    hu_path: Path = args.hu_image
    feature_path: Path = args.feature_map
    adrenal_mask_path: Path = args.adrenal_mask
    candidate_roi_path: Path = args.candidate_roi
    csv_output = bool(args.csv_output)

    print("HU image:", hu_path.resolve())
    print("Feature map:", feature_path.resolve())
    print("Adrenal mask:", adrenal_mask_path.resolve())
    print("Candidate ROI:", candidate_roi_path.resolve())
    print("STD DDOF:", STD_DDOF)

    hu_image, feature_image, adrenal_mask_arr, candidate_roi_arr = load_inputs(
        hu_path=hu_path,
        feature_path=feature_path,
        adrenal_mask_path=adrenal_mask_path,
        candidate_roi_path=candidate_roi_path,
    )
    fg_mask_arr, bg_mask_arr = build_fg_bg_masks(
        adrenal_mask_arr=adrenal_mask_arr,
        candidate_roi_arr=candidate_roi_arr,
    )

    print("Foreground voxels:", int(fg_mask_arr.sum()))
    print("Background voxels:", int(bg_mask_arr.sum()))

    fg_hu, bg_hu = extract_masked_values(
        hu_image,
        fg_mask_arr=fg_mask_arr,
        bg_mask_arr=bg_mask_arr,
        label="HU image",
    )
    fg_feature, bg_feature = extract_masked_values(
        feature_image,
        fg_mask_arr=fg_mask_arr,
        bg_mask_arr=bg_mask_arr,
        label="Feature map",
    )

    hu_classic = compute_classic_cnr(fg_hu, bg_hu, label="HU image")
    feature_classic = compute_classic_cnr(fg_feature, bg_feature, label="feature map")
    hu_robust = compute_robust_cnr(fg_hu, bg_hu, label="HU image")
    feature_robust = compute_robust_cnr(fg_feature, bg_feature, label="feature map")
    results_row = build_results_row(
        hu_classic=hu_classic,
        feature_classic=feature_classic,
        hu_robust=hu_robust,
        feature_robust=feature_robust,
        foreground_voxels=int(fg_mask_arr.sum()),
        background_voxels=int(bg_mask_arr.sum()),
    )
    print_results(results_row)
    if csv_output:
        print_results_csv_row(results_row)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
