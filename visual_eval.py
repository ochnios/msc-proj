"""Generate a standardized axial visualization board for one adrenal CT case."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import SimpleITK as sitk

from contrast_eval import (
    align_mask_to_reference_grid,
    reorient_mask_to_reference_axes,
    validate_binary_mask,
    validate_same_geometry,
)


HU_VMIN = -135
HU_VMAX = 215
CROP_PAD_VOXELS = 3
OUTPUT_SUFFIXES = {".png", ".pdf"}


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


def load_inputs(
    hu_path: Path,
    adrenal_mask_path: Path,
    candidate_roi_path: Path | None,
    rms_map_path: Path,
    sumentropy_map_path: Path,
    glrlm_glnu_map_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, np.ndarray]]:
    """Load inputs and validate their geometries against the HU image."""
    input_paths = [
        hu_path,
        adrenal_mask_path,
        rms_map_path,
        sumentropy_map_path,
        glrlm_glnu_map_path,
    ]
    if candidate_roi_path is not None:
        input_paths.append(candidate_roi_path)
    validate_input_paths(input_paths)

    hu_image = read_image(hu_path, sitk.sitkFloat32)
    adrenal_mask_image = read_image(adrenal_mask_path, sitk.sitkUInt8)
    validate_same_geometry(hu_image, adrenal_mask_image, "adrenal mask")
    candidate_roi_arr = None
    if candidate_roi_path is not None:
        candidate_roi_image = read_image(candidate_roi_path, sitk.sitkUInt8)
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
        candidate_roi_arr = sitk.GetArrayFromImage(candidate_roi_image)

    feature_images = {
        "RMS": read_image(rms_map_path, sitk.sitkFloat32),
        "GLCM Sum Entropy": read_image(sumentropy_map_path, sitk.sitkFloat32),
        "GLRLM GLN": read_image(glrlm_glnu_map_path, sitk.sitkFloat32),
    }
    for label, feature_image in feature_images.items():
        validate_same_geometry(hu_image, feature_image, label)

    hu_arr = sitk.GetArrayFromImage(hu_image)
    adrenal_mask_arr = sitk.GetArrayFromImage(adrenal_mask_image)
    feature_maps = {
        label: sitk.GetArrayFromImage(feature_image)
        for label, feature_image in feature_images.items()
    }
    validate_binary_mask(adrenal_mask_arr, "Adrenal mask")
    if candidate_roi_arr is not None:
        validate_binary_mask(candidate_roi_arr, "Candidate ROI")

    return (
        hu_arr,
        adrenal_mask_arr.astype(bool),
        None if candidate_roi_arr is None else candidate_roi_arr.astype(bool),
        feature_maps,
    )


def validate_masks(adrenal_mask_arr: np.ndarray, candidate_roi_arr: np.ndarray | None) -> None:
    """Validate the required relation between the adrenal and candidate masks."""
    if not np.any(adrenal_mask_arr):
        raise ValueError("Adrenal mask cannot be empty.")
    if candidate_roi_arr is None:
        return
    if not np.any(candidate_roi_arr):
        raise ValueError("Candidate ROI cannot be empty.")
    if np.any(candidate_roi_arr & ~adrenal_mask_arr):
        raise ValueError("Candidate ROI must be a subset of the adrenal mask.")


def select_candidate_slice(candidate_roi_arr: np.ndarray) -> int:
    """Select the candidate ROI slice with the most ROI voxels."""
    candidate_counts = candidate_roi_arr.sum(axis=(1, 2))
    candidate_slices = np.flatnonzero(candidate_counts)
    max_count = candidate_counts[candidate_slices].max()
    tied_slices = candidate_slices[candidate_counts[candidate_slices] == max_count]
    candidate_range_center = (candidate_slices[0] + candidate_slices[-1]) / 2.0
    return int(min(tied_slices, key=lambda z: (abs(z - candidate_range_center), z)))


def select_control_slice(adrenal_mask_arr: np.ndarray) -> int:
    """Select the largest adrenal-mask slice, resolving ties near mask center."""
    adrenal_counts = adrenal_mask_arr.sum(axis=(1, 2))
    adrenal_slices = np.flatnonzero(adrenal_counts)
    max_count = adrenal_counts[adrenal_slices].max()
    tied_slices = adrenal_slices[adrenal_counts[adrenal_slices] == max_count]
    adrenal_range_center = (adrenal_slices[0] + adrenal_slices[-1]) / 2.0
    return int(min(tied_slices, key=lambda z: (abs(z - adrenal_range_center), z)))


def compute_crop_slices(
    adrenal_mask_slice: np.ndarray,
    pad_voxels: int = CROP_PAD_VOXELS,
) -> tuple[slice, slice]:
    """Return a padded y/x crop around the adrenal mask on one axial slice."""
    coords = np.argwhere(adrenal_mask_slice)
    if coords.size == 0:
        raise ValueError("Selected slice does not contain adrenal-mask voxels.")

    y_min, x_min = np.maximum(coords.min(axis=0) - pad_voxels, 0)
    y_max, x_max = np.minimum(
        coords.max(axis=0) + 1 + pad_voxels,
        np.array(adrenal_mask_slice.shape),
    )
    return slice(int(y_min), int(y_max)), slice(int(x_min), int(x_max))


def normalize_map_inside_mask(map_arr: np.ndarray, adrenal_mask_arr: np.ndarray, label: str) -> np.ndarray:
    """Clip map values by P1/P99 in the adrenal mask and normalize to 0-1."""
    mask_values = map_arr[adrenal_mask_arr]
    finite_values = mask_values[np.isfinite(mask_values)]
    if finite_values.size == 0:
        raise ValueError(f"{label} has no finite values inside the adrenal mask.")

    p1, p99 = np.percentile(finite_values, [1.0, 99.0])
    if not np.isfinite(p1) or not np.isfinite(p99) or p99 <= p1:
        raise ValueError(f"{label} has invalid P1/P99 normalization range: {p1} to {p99}.")

    normalized = (np.clip(map_arr, p1, p99) - p1) / (p99 - p1)
    return normalized.astype(np.float32)


def draw_candidate_contour(axis: plt.Axes, candidate_roi_crop: np.ndarray) -> None:
    """Draw an exact voxel-boundary contour without interpolation or filling."""
    segments: list[list[tuple[float, float]]] = []
    height, width = candidate_roi_crop.shape
    for y, x in np.argwhere(candidate_roi_crop):
        if y == 0 or not candidate_roi_crop[y - 1, x]:
            segments.append([(x - 0.5, y - 0.5), (x + 0.5, y - 0.5)])
        if y == height - 1 or not candidate_roi_crop[y + 1, x]:
            segments.append([(x - 0.5, y + 0.5), (x + 0.5, y + 0.5)])
        if x == 0 or not candidate_roi_crop[y, x - 1]:
            segments.append([(x - 0.5, y - 0.5), (x - 0.5, y + 0.5)])
        if x == width - 1 or not candidate_roi_crop[y, x + 1]:
            segments.append([(x + 0.5, y - 0.5), (x + 0.5, y + 0.5)])

    axis.add_collection(
        LineCollection(segments, colors="cyan", linewidths=1.0, antialiaseds=False)
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_board(
    hu_arr: np.ndarray,
    adrenal_mask_arr: np.ndarray,
    candidate_roi_arr: np.ndarray | None,
    feature_maps: dict[str, np.ndarray],
    output_path: Path,
    show: bool,
    control: bool,
) -> None:
    """Render and save the four-panel visualization board."""
    if control:
        slice_z = select_control_slice(adrenal_mask_arr)
    else:
        if candidate_roi_arr is None:
            raise ValueError("Candidate ROI is required for a suspicious-case visualization.")
        slice_z = select_candidate_slice(candidate_roi_arr)
    crop_y, crop_x = compute_crop_slices(adrenal_mask_arr[slice_z])
    print("Selected axial slice z:", slice_z)
    print("Crop y/x:", (crop_y.start, crop_y.stop), (crop_x.start, crop_x.stop))

    hu_crop = hu_arr[slice_z, crop_y, crop_x]
    adrenal_crop = adrenal_mask_arr[slice_z, crop_y, crop_x]
    candidate_crop = (
        None if candidate_roi_arr is None else candidate_roi_arr[slice_z, crop_y, crop_x]
    )

    figure = plt.figure(figsize=(16, 4.5), constrained_layout=True)
    grid = GridSpec(1, 6, figure=figure, width_ratios=[1, 0.04, 1, 1, 1, 0.04])
    axes = [
        figure.add_subplot(grid[0, 0]),
        figure.add_subplot(grid[0, 2]),
        figure.add_subplot(grid[0, 3]),
        figure.add_subplot(grid[0, 4]),
    ]
    hu_colorbar_axis = figure.add_subplot(grid[0, 1])
    feature_colorbar_axis = figure.add_subplot(grid[0, 5])

    hu_image = axes[0].imshow(
        hu_crop,
        cmap="gray",
        vmin=HU_VMIN,
        vmax=HU_VMAX,
        interpolation="nearest",
    )
    axes[0].set_title("TK (HU)")
    if candidate_crop is not None:
        draw_candidate_contour(axes[0], candidate_crop)
    hu_colorbar = figure.colorbar(hu_image, cax=hu_colorbar_axis)
    hu_colorbar.set_label("Wartość HU")

    feature_image = None
    for axis, (label, map_arr) in zip(
        axes[1:],
        feature_maps.items(),
        strict=True,
    ):
        normalized_map = normalize_map_inside_mask(map_arr, adrenal_mask_arr, label)
        map_crop = normalized_map[slice_z, crop_y, crop_x]
        masked_crop = np.ma.masked_where(~adrenal_crop | ~np.isfinite(map_crop), map_crop)
        feature_image = axis.imshow(
            masked_crop,
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        axis.set_title(label)
        if candidate_crop is not None:
            draw_candidate_contour(axis, candidate_crop)
    if feature_image is None:
        raise RuntimeError("No feature maps were provided.")
    feature_colorbar = figure.colorbar(feature_image, cax=feature_colorbar_axis)
    feature_colorbar.set_label("Wartość znormalizowana (0–1)")

    for axis in axes:
        axis.set_axis_off()
        axis.set_aspect("equal")

    if candidate_crop is not None:
        figure.legend(
            handles=[
                Line2D(
                    [0],
                    [1],
                    color="cyan",
                    linewidth=1.0,
                    label="Ręcznie wyznaczony ROI",
                )
            ],
            loc="lower center",
            ncol=1,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    print("Saved board:", output_path.resolve())

    if show:
        plt.show()
    plt.close(figure)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build and return the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate a four-panel axial visualization board for a suspicious or "
            "control adrenal case."
        )
    )
    parser.add_argument("--hu-image", type=Path, required=True, help="Path to the CT HU image.")
    parser.add_argument(
        "--adrenal-mask", type=Path, required=True, help="Path to the binary adrenal mask."
    )
    parser.add_argument(
        "--candidate-roi", type=Path, help="Path to the binary candidate ROI mask."
    )
    parser.add_argument(
        "--control",
        action="store_true",
        help="Render a control case without a candidate ROI.",
    )
    parser.add_argument("--rms-map", type=Path, required=True, help="Path to the raw RMS map.")
    parser.add_argument(
        "--sumentropy-map",
        type=Path,
        required=True,
        help="Path to the raw GLCM Sum Entropy map.",
    )
    parser.add_argument(
        "--glrlm-glnu-map",
        type=Path,
        required=True,
        help="Path to the raw GLRLM Gray Level Non-Uniformity map.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output board path (.png or .pdf).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Also display the board interactively after saving it.",
    )
    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the CLI visualization pipeline."""
    args = build_parser().parse_args()
    if args.output.suffix.lower() not in OUTPUT_SUFFIXES:
        allowed = ", ".join(sorted(OUTPUT_SUFFIXES))
        raise ValueError(f"--output must use one of: {allowed}")
    if args.control and args.candidate_roi is not None:
        raise ValueError("--control cannot be combined with --candidate-roi.")
    if not args.control and args.candidate_roi is None:
        raise ValueError("--candidate-roi is required unless --control is specified.")

    print("HU image:", args.hu_image.resolve())
    print("Adrenal mask:", args.adrenal_mask.resolve())
    if args.candidate_roi is not None:
        print("Candidate ROI:", args.candidate_roi.resolve())
    print("RMS map:", args.rms_map.resolve())
    print("GLCM Sum Entropy map:", args.sumentropy_map.resolve())
    print("GLRLM GLN map:", args.glrlm_glnu_map.resolve())
    print("Output:", args.output.resolve())

    hu_arr, adrenal_mask_arr, candidate_roi_arr, feature_maps = load_inputs(
        hu_path=args.hu_image,
        adrenal_mask_path=args.adrenal_mask,
        candidate_roi_path=args.candidate_roi,
        rms_map_path=args.rms_map,
        sumentropy_map_path=args.sumentropy_map,
        glrlm_glnu_map_path=args.glrlm_glnu_map,
    )
    validate_masks(adrenal_mask_arr, candidate_roi_arr)
    render_board(
        hu_arr=hu_arr,
        adrenal_mask_arr=adrenal_mask_arr,
        candidate_roi_arr=candidate_roi_arr,
        feature_maps=feature_maps,
        output_path=args.output,
        show=bool(args.show),
        control=bool(args.control),
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
