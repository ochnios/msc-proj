from pathlib import Path, PurePosixPath

from remotezip import RemoteZip

URLS = (
    "https://zenodo.org/records/7262581/files/amos22.zip?download=1",
    "https://zenodo.org/records/7262757/files/amos22_unlabeled_ct_5000_5399.zip?download=1",
    "https://zenodo.org/records/7262757/files/amos22_unlabeled_ct_5400_5899.zip?download=1",
    "https://zenodo.org/records/7295661/files/amos22_unlabeled_ct_5900_6199.zip?download=1",
    "https://zenodo.org/records/7295661/files/amos22_unlabeled_ct_6200_6899.zip?download=1",
)

TARGET_CASES = {
    "amos_5113",
    "amos_0323",
    "amos_6188",
    "amos_5569",
    "amos_6146",
    "amos_0290",
    "amos_5808",
    "amos_6407",
    "amos_5854",
    "amos_6762",
    "amos_6781"
}
OUTPUT_DIR = Path("data/amos_subset")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target_filenames = {f"{case}.nii.gz" for case in TARGET_CASES}
    found_cases: set[str] = set()
    extracted_count = 0

    try:
        for url in URLS:
            print(f"Checking {url}...")
            with RemoteZip(url) as archive:
                members = [
                    member
                    for member in archive.namelist()
                    if PurePosixPath(member).name in target_filenames
                ]

                found_cases.update(
                    PurePosixPath(member).stem.removesuffix(".nii") for member in members
                )

                for member in members:
                    destination = OUTPUT_DIR.joinpath(*PurePosixPath(member).parts)
                    if destination.exists():
                        print(f"Skipping existing {member}")
                        continue

                    print(f"Extracting {member}...")
                    archive.extract(member, path=OUTPUT_DIR)
                    extracted_count += 1

    except Exception as error:
        raise SystemExit(f"Error downloading AMOS cases: {error}") from error

    missing_cases = TARGET_CASES - found_cases
    if missing_cases:
        print(f"Warning: cases not found: {', '.join(sorted(missing_cases))}")

    print(f"Finished. Downloaded {extracted_count} file(s) to {OUTPUT_DIR}.")


if __name__ == "__main__":
    main()