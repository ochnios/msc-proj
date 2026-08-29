"""TotalSegmentator segmentation pipeline"""

import argparse
from pathlib import Path
from totalsegmentator.python_api import totalsegmentator


DEFAULT_OUTPUT_ROOT = Path(".") / "outputs"
DEFAULT_TASK = "total"
DEFAULT_ROI_SUBSET = ["adrenal_gland_right", "adrenal_gland_left"]
DEFAULT_USE_ML = True
DEFAULT_ROBUST_SEGMENTATION = True
ROBUST_RESAMPLING_ORDER = 3
STANDARD_RESAMPLING_ORDER = 1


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


def validate_device(device: str) -> str:
    """Validate requested device ('cpu'|'cuda')."""
    dev = device.lower().strip()
    if dev not in {"cpu", "cuda"}:
        raise ValueError("--device must be one of: cpu, cuda")
    if dev == "cuda":
        try:
            import torch
        except Exception as exc:
            raise RuntimeError(
                "CUDA device requested but PyTorch is not available."
            ) from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")
    return dev


def dicom_series_to_nifti(dicom_dir: Path, out_nifti: Path) -> Path:
    """Convert DICOM series in a folder to a single NIfTI file."""
    if not dicom_dir.exists():
        raise FileNotFoundError(f"DICOM dir not found: {dicom_dir}")
    if not dicom_dir.is_dir():
        raise NotADirectoryError(f"DICOM path is not a directory: {dicom_dir}")

    import SimpleITK as sitk

    out_nifti.parent.mkdir(parents=True, exist_ok=True)
    series_uids = list(
        sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(dicom_dir), useSeriesDetails=True)
        or []
    )
    if not series_uids:
        raise FileNotFoundError(f"No DICOM series found in {dicom_dir}")

    dicom_files = list(
        sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
            str(dicom_dir), series_uids[0], useSeriesDetails=True
        )
    )
    if not dicom_files:
        raise FileNotFoundError(f"No files for series {series_uids[0]} in {dicom_dir}")

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(dicom_files)
    sitk.WriteImage(reader.Execute(), str(out_nifti))
    return out_nifti


def resolve_case_inputs(image_path: Path, output_dir: Path, case_id: str) -> Path:
    """Resolve input NIfTI path from --image."""
    if image_path.is_dir():
        input_nifti = output_dir / f"{case_id}-converted.nii.gz"
        print("Using DICOM case:", image_path)
        dicom_series_to_nifti(image_path, input_nifti)
        return input_nifti

    return image_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build and return the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Run TotalSegmentator from either a DICOM series folder or a NIfTI image. "
            "If a folder is provided, it is converted to NIfTI in the output directory."
        )
    )
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to either a DICOM folder or a NIfTI file (.nii/.nii.gz).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to outputs/<case_id>.",
    )
    parser.add_argument("--task", type=str, default=DEFAULT_TASK)
    parser.add_argument(
        "--roi-subset",
        nargs="+",
        default=list(DEFAULT_ROI_SUBSET),
        help="Optional ROI subset to segment (names as used by TotalSegmentator).",
    )
    parser.add_argument(
        "--ml",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_USE_ML,
        help="Save results in multilabel file or not.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for inference: cpu, cuda.",
    )
    parser.add_argument(
        "--robust-segmentation",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_ROBUST_SEGMENTATION,
        help="Enable higher-order resampling and robust cropping.",
    )
    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the CLI pipeline for TotalSegmentator inference."""
    args = build_parser().parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"--image not found: {image_path}")

    case_id = image_path.name if image_path.is_dir() else strip_nii_suffix(image_path)
    output_dir: Path = args.output_dir or (DEFAULT_OUTPUT_ROOT / case_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_nifti = resolve_case_inputs(image_path=image_path, output_dir=output_dir, case_id=case_id)
    device = validate_device(args.device)
    out_seg = output_dir / f"{case_id}-seg.nii.gz"

    print("CASE_ID:", case_id)
    print("Input NIfTI:", input_nifti.resolve())
    print("Output seg:", out_seg.resolve())
    print("Task:", args.task)
    print("ROI subset:", args.roi_subset)
    print("ML:", bool(args.ml))
    print("Device:", device)
    print("Robust segmentation:", bool(args.robust_segmentation))

    totalsegmentator(
        input_nifti,
        out_seg,
        task=args.task,
        roi_subset=list(args.roi_subset) if args.roi_subset else None,
        ml=bool(args.ml),
        device=device,
        higher_order_resampling=bool(args.robust_segmentation),
        resampling_order=(
            ROBUST_RESAMPLING_ORDER
            if args.robust_segmentation
            else STANDARD_RESAMPLING_ORDER
        ),
        robust_crop=bool(args.robust_segmentation),
    )


if __name__ == "__main__":
    main()
