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
FEATURE_NORM_P_LOW = 0.5
FEATURE_NORM_P_HIGH = 99.5
CROP_PAD_VOXELS = 3
SCALE_BAR_LENGTHS_MM = (10.0, 5.0, 2.0)
OUTPUT_SUFFIXES = {".png", ".pdf"}
SINGLE_FEATURE_LABELS = {
    "rms": "RMS",
    "sumentropy": "GLCM Sum Entropy",
    "glrlm_glnu": "GLRLM GLN",
}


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


def load_labeled_maps(
    hu_path: Path,
    adrenal_mask_path: Path,
    candidate_roi_path: Path | None,
    feature_paths: dict[str, Path],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, np.ndarray], tuple[float, float, float]]:
    """Load HU, masks, and labeled feature maps on the HU geometry.

    Dictionary order is preserved and becomes panel order in ``render_board``.
    """
    if not feature_paths:
        raise ValueError("At least one feature map path is required.")

    input_paths = [hu_path, adrenal_mask_path, *feature_paths.values()]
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
        label: read_image(path, sitk.sitkFloat32) for label, path in feature_paths.items()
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
        hu_image.GetSpacing(),
    )


def load_inputs(
    hu_path: Path,
    adrenal_mask_path: Path,
    candidate_roi_path: Path | None,
    rms_map_path: Path | None = None,
    sumentropy_map_path: Path | None = None,
    glrlm_glnu_map_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, np.ndarray], tuple[float, float, float]]:
    """Load the standard feature maps and validate them against the HU image."""
    feature_paths = {
        label: path
        for label, path in (
            ("RMS", rms_map_path),
            ("GLCM Sum Entropy", sumentropy_map_path),
            ("GLRLM GLN", glrlm_glnu_map_path),
        )
        if path is not None
    }
    return load_labeled_maps(
        hu_path=hu_path,
        adrenal_mask_path=adrenal_mask_path,
        candidate_roi_path=candidate_roi_path,
        feature_paths=feature_paths,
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


def normalize_map_inside_mask(
    map_arr: np.ndarray,
    adrenal_mask_arr: np.ndarray,
    label: str,
    p_low: float = FEATURE_NORM_P_LOW,
    p_high: float = FEATURE_NORM_P_HIGH,
) -> np.ndarray:
    """Clip map values by mask percentiles and normalize to 0-1."""
    mask_values = map_arr[adrenal_mask_arr]
    finite_values = mask_values[np.isfinite(mask_values)]
    if finite_values.size == 0:
        raise ValueError(f"{label} has no finite values inside the adrenal mask.")

    value_low, value_high = np.percentile(finite_values, [p_low, p_high])
    if not np.isfinite(value_low) or not np.isfinite(value_high) or value_high <= value_low:
        raise ValueError(
            f"{label} has invalid P{p_low:g}/P{p_high:g} normalization range: "
            f"{value_low} to {value_high}."
        )

    normalized = (np.clip(map_arr, value_low, value_high) - value_low) / (
        value_high - value_low
    )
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


def choose_scale_bar_length_mm(width_px: int, spacing_x_mm: float) -> float:
    """Pick a round scale-bar length that fits in the crop."""
    max_length_mm = 0.4 * float(width_px) * spacing_x_mm
    for length_mm in SCALE_BAR_LENGTHS_MM:
        if length_mm <= max_length_mm:
            return length_mm
    return SCALE_BAR_LENGTHS_MM[-1]


def draw_scale_bar(axis: plt.Axes, spacing_x_mm: float, crop_shape: tuple[int, int]) -> None:
    """Draw a millimetre scale bar in the lower-left of an axial panel.

    The labelled length is the full bar. Short intermediate ticks indicate
    1 mm divisions while the taller end-caps define the labelled extent.
    """
    if not np.isfinite(spacing_x_mm) or spacing_x_mm <= 0.0:
        raise ValueError(f"Invalid in-plane spacing for scale bar: {spacing_x_mm}")

    height, width = crop_shape
    length_mm = choose_scale_bar_length_mm(width, spacing_x_mm)
    length_px = length_mm / spacing_x_mm
    n_segments = max(int(round(length_mm)), 1)
    cap_height = min(0.8, 0.05 * float(height))
    minor_tick_height = 0.25 * cap_height
    x0 = 1.0
    x1 = x0 + length_px
    y0 = float(height) - 0.65

    segments: list[list[tuple[float, float]]] = [
        [(x0, y0), (x1, y0)],
        [(x0, y0), (x0, y0 - cap_height)],
        [(x1, y0), (x1, y0 - cap_height)],
    ]
    if n_segments > 1:
        for tick_index in range(1, n_segments):
            x_tick = x0 + (tick_index / n_segments) * length_px
            segments.append([(x_tick, y0), (x_tick, y0 - minor_tick_height)])

    axis.add_collection(
        LineCollection(
            segments,
            colors="black",
            linewidths=0.7,
            antialiaseds=True,
            zorder=5,
        )
    )
    axis.text(
        0.5 * (x0 + x1),
        y0 - cap_height - 0.2,
        f"{length_mm:g} mm",
        ha="center",
        va="bottom",
        color="black",
        fontsize=7,
        zorder=5,
        clip_on=False,
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _render_pairwise_board(
    hu_crop: np.ndarray,
    adrenal_crop: np.ndarray,
    candidate_crop: np.ndarray | None,
    adrenal_mask_arr: np.ndarray,
    feature_maps: dict[str, np.ndarray],
    slice_z: int,
    crop_y: slice,
    crop_x: slice,
    spacing_xyz: tuple[float, float, float],
    output_path: Path,
    show: bool,
    hu_vmin: float,
    hu_vmax: float,
    feature_norm_p_low: float,
    feature_norm_p_high: float,
) -> None:
    """Render HU plus a single feature map. Used only with --single-feature."""
    label, map_arr = next(iter(feature_maps.items()))
    figure = plt.figure(figsize=(8.2, 4.5), constrained_layout=True)
    grid = GridSpec(1, 4, figure=figure, width_ratios=[1, 0.04, 1, 0.04])
    hu_axis = figure.add_subplot(grid[0, 0])
    hu_colorbar_axis = figure.add_subplot(grid[0, 1])
    feature_axis = figure.add_subplot(grid[0, 2])
    feature_colorbar_axis = figure.add_subplot(grid[0, 3])

    hu_masked = np.ma.masked_where(~adrenal_crop | ~np.isfinite(hu_crop), hu_crop)
    hu_image = hu_axis.imshow(
        hu_masked,
        cmap="gray",
        vmin=hu_vmin,
        vmax=hu_vmax,
        interpolation="nearest",
    )
    hu_axis.set_title("TK (HU)")
    if candidate_crop is not None:
        draw_candidate_contour(hu_axis, candidate_crop)
    draw_scale_bar(hu_axis, spacing_xyz[0], hu_crop.shape)
    hu_colorbar = figure.colorbar(hu_image, cax=hu_colorbar_axis)
    hu_colorbar.set_label("Wartość HU")

    normalized_map = normalize_map_inside_mask(
        map_arr,
        adrenal_mask_arr,
        label,
        p_low=feature_norm_p_low,
        p_high=feature_norm_p_high,
    )
    map_crop = normalized_map[slice_z, crop_y, crop_x]
    masked_crop = np.ma.masked_where(~adrenal_crop | ~np.isfinite(map_crop), map_crop)
    feature_image = feature_axis.imshow(
        masked_crop,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    feature_axis.set_title(label)
    if candidate_crop is not None:
        draw_candidate_contour(feature_axis, candidate_crop)
    feature_colorbar = figure.colorbar(feature_image, cax=feature_colorbar_axis)
    feature_colorbar.set_label("Wartość znormalizowana (0–1)")

    for axis in (hu_axis, feature_axis):
        axis.set_axis_off()
        axis.set_aspect("equal")
        axis.set_facecolor("white")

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


def render_board(
    hu_arr: np.ndarray,
    adrenal_mask_arr: np.ndarray,
    candidate_roi_arr: np.ndarray | None,
    feature_maps: dict[str, np.ndarray],
    spacing_xyz: tuple[float, float, float],
    output_path: Path,
    show: bool,
    control: bool,
    hu_vmin: float = HU_VMIN,
    hu_vmax: float = HU_VMAX,
    feature_norm_p_low: float = FEATURE_NORM_P_LOW,
    feature_norm_p_high: float = FEATURE_NORM_P_HIGH,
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
    print("In-plane spacing x (mm):", spacing_xyz[0])

    hu_crop = hu_arr[slice_z, crop_y, crop_x]
    adrenal_crop = adrenal_mask_arr[slice_z, crop_y, crop_x]
    candidate_crop = (
        None if candidate_roi_arr is None else candidate_roi_arr[slice_z, crop_y, crop_x]
    )

    if len(feature_maps) == 1:
        _render_pairwise_board(
            hu_crop=hu_crop,
            adrenal_crop=adrenal_crop,
            candidate_crop=candidate_crop,
            adrenal_mask_arr=adrenal_mask_arr,
            feature_maps=feature_maps,
            slice_z=slice_z,
            crop_y=crop_y,
            crop_x=crop_x,
            spacing_xyz=spacing_xyz,
            output_path=output_path,
            show=show,
            hu_vmin=hu_vmin,
            hu_vmax=hu_vmax,
            feature_norm_p_low=feature_norm_p_low,
            feature_norm_p_high=feature_norm_p_high,
        )
        return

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

    hu_masked = np.ma.masked_where(~adrenal_crop | ~np.isfinite(hu_crop), hu_crop)
    hu_image = axes[0].imshow(
        hu_masked,
        cmap="gray",
        vmin=hu_vmin,
        vmax=hu_vmax,
        interpolation="nearest",
    )
    axes[0].set_title("TK (HU)")
    if candidate_crop is not None:
        draw_candidate_contour(axes[0], candidate_crop)
    draw_scale_bar(axes[0], spacing_xyz[0], hu_crop.shape)
    hu_colorbar = figure.colorbar(hu_image, cax=hu_colorbar_axis)
    hu_colorbar.set_label("Wartość HU")

    feature_image = None
    for axis, (label, map_arr) in zip(
        axes[1:],
        feature_maps.items(),
        strict=True,
    ):
        normalized_map = normalize_map_inside_mask(
            map_arr,
            adrenal_mask_arr,
            label,
            p_low=feature_norm_p_low,
            p_high=feature_norm_p_high,
        )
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
        axis.set_facecolor("white")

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
    parser.add_argument("--rms-map", type=Path, help="Path to the raw RMS map.")
    parser.add_argument(
        "--sumentropy-map",
        type=Path,
        help="Path to the raw GLCM Sum Entropy map.",
    )
    parser.add_argument(
        "--glrlm-glnu-map",
        type=Path,
        help="Path to the raw GLRLM Gray Level Non-Uniformity map.",
    )
    parser.add_argument(
        "--single-feature",
        choices=tuple(SINGLE_FEATURE_LABELS),
        help=(
            "Render HU plus only this feature map. Default is the four-panel board "
            "with all three maps."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output board path (.png or .pdf).",
    )
    parser.add_argument(
        "--hu-vmin",
        type=float,
        default=HU_VMIN,
        help="Lower bound of the HU display window.",
    )
    parser.add_argument(
        "--hu-vmax",
        type=float,
        default=HU_VMAX,
        help="Upper bound of the HU display window.",
    )
    parser.add_argument(
        "--feature-norm-p-low",
        type=float,
        default=FEATURE_NORM_P_LOW,
        help="Lower percentile for feature-map display normalization.",
    )
    parser.add_argument(
        "--feature-norm-p-high",
        type=float,
        default=FEATURE_NORM_P_HIGH,
        help="Upper percentile for feature-map display normalization.",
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
    if args.hu_vmin >= args.hu_vmax:
        raise ValueError("--hu-vmin must be less than --hu-vmax.")
    if not 0.0 <= args.feature_norm_p_low < args.feature_norm_p_high <= 100.0:
        raise ValueError(
            "--feature-norm-p-low and --feature-norm-p-high must satisfy "
            "0 <= low < high <= 100."
        )
    map_args = {
        "rms": args.rms_map,
        "sumentropy": args.sumentropy_map,
        "glrlm_glnu": args.glrlm_glnu_map,
    }
    if args.single_feature is None:
        missing_maps = [name for name, path in map_args.items() if path is None]
        if missing_maps:
            raise ValueError(
                "The four-panel board requires --rms-map, --sumentropy-map, and "
                "--glrlm-glnu-map. Use --single-feature to render one map."
            )
    elif map_args[args.single_feature] is None:
        flag = {
            "rms": "--rms-map",
            "sumentropy": "--sumentropy-map",
            "glrlm_glnu": "--glrlm-glnu-map",
        }[args.single_feature]
        raise ValueError(f"{flag} is required with --single-feature {args.single_feature}.")

    print("HU image:", args.hu_image.resolve())
    print("Adrenal mask:", args.adrenal_mask.resolve())
    if args.candidate_roi is not None:
        print("Candidate ROI:", args.candidate_roi.resolve())
    if args.rms_map is not None:
        print("RMS map:", args.rms_map.resolve())
    if args.sumentropy_map is not None:
        print("GLCM Sum Entropy map:", args.sumentropy_map.resolve())
    if args.glrlm_glnu_map is not None:
        print("GLRLM GLN map:", args.glrlm_glnu_map.resolve())
    if args.single_feature is not None:
        print("Single feature:", SINGLE_FEATURE_LABELS[args.single_feature])
    print("HU window:", args.hu_vmin, args.hu_vmax)
    print("Feature normalization percentiles:", args.feature_norm_p_low, args.feature_norm_p_high)
    print("Output:", args.output.resolve())

    hu_arr, adrenal_mask_arr, candidate_roi_arr, feature_maps, spacing_xyz = load_inputs(
        hu_path=args.hu_image,
        adrenal_mask_path=args.adrenal_mask,
        candidate_roi_path=args.candidate_roi,
        rms_map_path=args.rms_map,
        sumentropy_map_path=args.sumentropy_map,
        glrlm_glnu_map_path=args.glrlm_glnu_map,
    )
    if args.single_feature is not None:
        selected_label = SINGLE_FEATURE_LABELS[args.single_feature]
        feature_maps = {selected_label: feature_maps[selected_label]}
    validate_masks(adrenal_mask_arr, candidate_roi_arr)
    render_board(
        hu_arr=hu_arr,
        adrenal_mask_arr=adrenal_mask_arr,
        candidate_roi_arr=candidate_roi_arr,
        feature_maps=feature_maps,
        spacing_xyz=spacing_xyz,
        output_path=args.output,
        show=bool(args.show),
        control=bool(args.control),
        hu_vmin=float(args.hu_vmin),
        hu_vmax=float(args.hu_vmax),
        feature_norm_p_low=float(args.feature_norm_p_low),
        feature_norm_p_high=float(args.feature_norm_p_high),
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
