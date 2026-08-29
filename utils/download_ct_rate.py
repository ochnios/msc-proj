import os
from pathlib import PurePosixPath

from huggingface_hub import hf_hub_download
from tqdm import tqdm

REPO_ID = "ibrahimhamamci/CT-RATE"
SPLIT = "train_fixed"
LOCAL_DIR = "data/ct_rate"

TARGET_CASES = {
    "train_1345_a_2.nii.gz",
    "train_2344_a_2.nii.gz",
    "train_3798_a_2.nii.gz",
    "train_4783_a_2.nii.gz",
    "train_5260_a_2.nii.gz",
    "train_7928_a_2.nii.gz",
    "train_8173_a_1.nii.gz",
    "train_9278_c_2.nii.gz",
    "train_10112_a_2.nii.gz",
    "train_19401_a_1.nii.gz",
    # control
    "train_2240_a_2.nii.gz"
    "train_8275_a_1.nii.gz",
}


def get_hf_token() -> str:
    """Return the first configured Hugging Face access token."""
    for variable in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGINGFACE_API_KEY"):
        token = os.getenv(variable)
        if token:
            return token
    raise RuntimeError(
        "Set HF_TOKEN, HUGGINGFACE_HUB_TOKEN, or HUGGINGFACE_API_KEY before "
        "downloading CT-RATE cases."
    )


def remote_subfolder(volume_name: str) -> str:
    """Build the CT-RATE repository subfolder for a VolumeName."""
    parts = PurePosixPath(volume_name).name.split("_")
    if len(parts) < 3:
        raise ValueError(
            f"Invalid VolumeName {volume_name!r}; expected at least three "
            "underscore-separated components."
        )

    patient_folder = "_".join(parts[:2])
    study_folder = "_".join(parts[:3])
    return f"dataset/{SPLIT}/{patient_folder}/{study_folder}"


def main() -> None:
    if not TARGET_CASES:
        raise SystemExit("Add one or more exact VolumeName values to TARGET_CASES.")

    token = get_hf_token()
    for volume_name in tqdm(sorted(TARGET_CASES), desc="Downloading CT-RATE cases"):
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            token=token,
            subfolder=remote_subfolder(volume_name),
            filename=volume_name,
            local_dir=LOCAL_DIR,
        )


if __name__ == "__main__":
    main()