"""Shared case list and paths for the qualitative evaluation helper."""

from __future__ import annotations

from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent.parent
OUTPUT_ROOT = REPO_ROOT / "final" / "output"
MANUAL_ROI_DIR = REPO_ROOT / "final" / "input" / "manual"
BOARDS_DIR = APP_DIR / "boards"
BIN_WIDTH = 25
KERNEL_VALUES = (1, 2, 3)
LABEL_BY_SIDE = {"right": 8, "left": 9}

FEATURES = (
    {
        "id": "rms",
        "label": "RMS",
        "panel": "RMS",
        "cli": "rms",
        "filename": "rootmeansquared",
        "first_order": True,
    },
    {
        "id": "glcm_se",
        "label": "GLCM-SE",
        "panel": "GLCM Sum Entropy",
        "cli": "sumentropy",
        "filename": "sumentropy",
        "first_order": False,
    },
    {
        "id": "glrlm_gln",
        "label": "GLRLM-GLN",
        "panel": "GLRLM GLN",
        "cli": "glrlm_glnu",
        "filename": "glrlm_glnu",
        "first_order": False,
    },
)
FEATURE_IDS = tuple(feature["id"] for feature in FEATURES)
FEATURE_BY_ID = {feature["id"]: feature for feature in FEATURES}

CASES = (
    {"case_id": "train_1345_a_2", "side": "left", "group": "suspicious"},
    {"case_id": "train_2344_a_2", "side": "left", "group": "suspicious"},
    {"case_id": "train_3798_a_2", "side": "right", "group": "suspicious"},
    {"case_id": "train_4783_a_2", "side": "right", "group": "suspicious"},
    {"case_id": "train_5260_a_2", "side": "left", "group": "suspicious"},
    {"case_id": "train_7928_a_2", "side": "left", "group": "suspicious"},
    {"case_id": "train_8173_a_1", "side": "right", "group": "suspicious"},
    {"case_id": "train_9278_c_2", "side": "left", "group": "suspicious"},
    {"case_id": "train_10112_a_2", "side": "left", "group": "suspicious"},
    {"case_id": "train_19401_a_1", "side": "right", "group": "suspicious"},
    {"case_id": "train_1345_a_2", "side": "right", "group": "contralateral"},
    {"case_id": "train_2344_a_2", "side": "right", "group": "contralateral"},
    {"case_id": "train_4783_a_2", "side": "left", "group": "contralateral"},
    {"case_id": "train_7928_a_2", "side": "right", "group": "contralateral"},
    {"case_id": "train_8173_a_1", "side": "left", "group": "contralateral"},
    {"case_id": "train_9278_c_2", "side": "right", "group": "contralateral"},
    {"case_id": "train_10112_a_2", "side": "right", "group": "contralateral"},
    {"case_id": "train_19401_a_1", "side": "left", "group": "contralateral"},
)


def case_output_dir(case: dict) -> Path:
    return OUTPUT_ROOT / case["case_id"] / case["side"]


def case_label(case: dict) -> int:
    return LABEL_BY_SIDE[case["side"]]


def hu_image_path(case: dict) -> Path:
    return case_output_dir(case) / f"{case['case_id']}_{case_label(case)}_intensity_raw.nii.gz"


def adrenal_mask_path(case: dict) -> Path:
    return case_output_dir(case) / f"{case['case_id']}_{case_label(case)}_roi_mask.nii.gz"


def candidate_roi_path(case: dict) -> Path:
    return MANUAL_ROI_DIR / (
        f"{case['case_id']}_{case_label(case)}_seg_suspicious_candidate.nii.gz"
    )


def feature_map_path(case: dict, feature: dict, kernel: int) -> Path:
    bin_token = "Nd" if feature["first_order"] else str(BIN_WIDTH)
    return case_output_dir(case) / (
        f"{case['case_id']}_{case_label(case)}_{feature['filename']}"
        f"_bin{bin_token}_kernel{kernel}_raw.nii.gz"
    )


def pairwise_board_path(case: dict, feature: dict, kernel: int) -> Path:
    return (
        BOARDS_DIR
        / feature["id"]
        / case["group"]
        / f"{case['case_id']}_{case['side']}_bin{BIN_WIDTH}_kernel{kernel}.pdf"
    )


def iter_observations():
    for feature in FEATURES:
        for case in CASES:
            yield case, feature
