"""Generate HU + one-feature boards for the qualitative evaluation helper."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from qualitative_eval_data import (
    BOARDS_DIR,
    CASES,
    FEATURE_BY_ID,
    FEATURES,
    KERNEL_VALUES,
    REPO_ROOT,
    adrenal_mask_path,
    candidate_roi_path,
    feature_map_path,
    hu_image_path,
    pairwise_board_path,
)


sys.path.insert(0, str(REPO_ROOT))
from visual_eval import load_inputs, render_board, validate_masks  # noqa: E402


def selected_cases(case_id: str | None, side: str | None) -> tuple[dict, ...]:
    cases = CASES
    if case_id is not None:
        cases = tuple(case for case in cases if case["case_id"] == case_id)
    if side is not None:
        cases = tuple(case for case in cases if case["side"] == side)
    if not cases:
        raise SystemExit(f"No protocol cases match case_id={case_id!r}, side={side!r}.")
    return cases


def generate_one(case: dict, feature: dict, kernel: int, overwrite: bool) -> Path:
    output_path = pairwise_board_path(case, feature, kernel)
    if output_path.exists() and not overwrite:
        print(f"Skip existing: {output_path}")
        return output_path

    map_path = feature_map_path(case, feature, kernel)
    candidate = None if case["group"] != "suspicious" else candidate_roi_path(case)
    required = [hu_image_path(case), adrenal_mask_path(case), map_path]
    if candidate is not None:
        required.append(candidate)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing inputs for {output_path.name}: {missing}")

    load_kwargs = {
        "hu_path": hu_image_path(case),
        "adrenal_mask_path": adrenal_mask_path(case),
        "candidate_roi_path": candidate,
        "rms_map_path": None,
        "sumentropy_map_path": None,
        "glrlm_glnu_map_path": None,
    }
    if feature["cli"] == "rms":
        load_kwargs["rms_map_path"] = map_path
    elif feature["cli"] == "sumentropy":
        load_kwargs["sumentropy_map_path"] = map_path
    else:
        load_kwargs["glrlm_glnu_map_path"] = map_path

    hu_arr, adrenal_mask_arr, candidate_roi_arr, feature_maps, spacing_xyz = load_inputs(
        **load_kwargs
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
        control=case["group"] != "suspicious",
    )
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pre-generate pairwise HU/feature boards for qualitative evaluation."
    )
    parser.add_argument("--case-id")
    parser.add_argument("--side", choices=("left", "right"))
    parser.add_argument(
        "--feature",
        action="append",
        choices=tuple(FEATURE_BY_ID),
        help="Feature id to render. Repeatable. Default: all three.",
    )
    parser.add_argument(
        "--kernel",
        action="append",
        type=int,
        choices=KERNEL_VALUES,
        help="Kernel radius. Repeatable. Default: 1, 2, 3.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = selected_cases(args.case_id, args.side)
    features = tuple(FEATURE_BY_ID[feature_id] for feature_id in args.feature) if args.feature else FEATURES
    kernels = tuple(args.kernel) if args.kernel else KERNEL_VALUES
    print(f"Output root: {BOARDS_DIR}")
    generated = 0
    for case in cases:
        for feature in features:
            for kernel in kernels:
                generate_one(case, feature, kernel, overwrite=bool(args.overwrite))
                generated += 1
    print(f"Done. Processed {generated} board(s).")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
