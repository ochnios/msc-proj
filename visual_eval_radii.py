"""Save HU plus one feature at kernel radii 1, 2 and 3.

Panel order matches the standard four-panel board: TK (HU), then the same
feature at r=1, r=2 and r=3. Each feature panel is titled with the feature
name and the radius, for example ``RMS, r=1``.
Windowing, masking, crop, slice selection, colormap, contour, scale bar, and
per-map P0.5–P99.5 normalization all come from ``visual_eval.render_board``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from visual_eval import SINGLE_FEATURE_LABELS, load_labeled_maps, render_board, validate_masks


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "final" / "output" / "visual_eval" / "case_study"
KERNEL_RADII = (1, 2, 3)
LABEL_BY_SIDE = {"right": 8, "left": 9}
FEATURES = (
    {"name": "rootmeansquared", "bin_width": "Nd", "label": SINGLE_FEATURE_LABELS["rms"]},
    {"name": "sumentropy", "bin_width": "25", "label": SINGLE_FEATURE_LABELS["sumentropy"]},
    {"name": "glrlm_glnu", "bin_width": "25", "label": SINGLE_FEATURE_LABELS["glrlm_glnu"]},
)


def feature_map_path(
    case_id: str,
    side: str,
    label: int,
    feature_name: str,
    bin_width: str,
    kernel_radius: int,
) -> Path:
    """Return the raw feature-map path used by ``pipeline.ps1``."""
    return (
        REPO_ROOT
        / "final"
        / "output"
        / case_id
        / side
        / f"{case_id}_{label}_{feature_name}_bin{bin_width}_kernel{kernel_radius}_raw.nii.gz"
    )


def board_path(output_dir: Path, case_id: str, side: str, feature_name: str, bin_width: str) -> Path:
    """Return the case-study PDF path for one gland and one feature."""
    radii = "-".join(str(radius) for radius in KERNEL_RADII)
    return output_dir / f"{case_id}_{side}_{feature_name}_bin{bin_width}_kernel{radii}.pdf"


def render_case(case_id: str, output_dir: Path) -> list[Path]:
    """Render both glands and all three features for one case."""
    saved: list[Path] = []
    for side, label in LABEL_BY_SIDE.items():
        gland_dir = REPO_ROOT / "final" / "output" / case_id / side
        hu_path = gland_dir / f"{case_id}_{label}_intensity_raw.nii.gz"
        adrenal_mask_path = gland_dir / f"{case_id}_{label}_roi_mask.nii.gz"
        candidate_roi_path = (
            REPO_ROOT
            / "final"
            / "input"
            / "manual"
            / f"{case_id}_{label}_seg_suspicious_candidate.nii.gz"
        )
        suspicious = candidate_roi_path.exists()
        for feature in FEATURES:
            feature_paths = {
                f"{feature['label']}, r={radius}": feature_map_path(
                    case_id, side, label, feature["name"], feature["bin_width"], radius
                )
                for radius in KERNEL_RADII
            }
            output_path = board_path(
                output_dir, case_id, side, feature["name"], feature["bin_width"]
            )
            print(f"Rendering {output_path.name}")
            hu_arr, adrenal_mask_arr, candidate_roi_arr, feature_maps, spacing_xyz = load_labeled_maps(
                hu_path=hu_path,
                adrenal_mask_path=adrenal_mask_path,
                candidate_roi_path=candidate_roi_path if suspicious else None,
                feature_paths=feature_paths,
            )
            validate_masks(adrenal_mask_arr, candidate_roi_arr)
            render_board(
                hu_arr=hu_arr,
                adrenal_mask_arr=adrenal_mask_arr,
                candidate_roi_arr=candidate_roi_arr,
                feature_maps=feature_maps,
                spacing_xyz=spacing_xyz,
                output_path=output_path,
                show=False,
                control=not suspicious,
            )
            saved.append(output_path)
    return saved


def build_parser() -> argparse.ArgumentParser:
    """Build the case-study command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Render HU plus one feature at kernel radii 1, 2 and 3 "
            "for both adrenals of one case."
        )
    )
    parser.add_argument("--case-id", required=True, help="Case id, for example train_2344_a_2.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the six PDF boards.",
    )
    return parser


def main() -> None:
    """Render the six radius-comparison boards for the requested case."""
    args = build_parser().parse_args()
    saved = render_case(args.case_id, args.output_dir)
    print(f"Saved {len(saved)} boards in {args.output_dir.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
