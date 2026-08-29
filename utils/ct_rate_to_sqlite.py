#!/usr/bin/env python3
"""
Import CT-RATE train reports + selected metadata into a single SQLite table.

Joins on VolumeName (inner join). Only a small subset of DICOM metadata is kept:
patient, scanner, reconstruction kernel, and voxel geometry.
"""

from __future__ import annotations

import argparse
import ast
import csv
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REPORTS = SCRIPT_DIR / "data" / "ct_rate_train_reports.csv"
DEFAULT_METADATA = SCRIPT_DIR / "data" / "ct_rate_train_metadata.csv"
DEFAULT_DB = SCRIPT_DIR / "data" / "ct_rate.db"

TABLE_NAME = "ct_rate"

COLUMNS: List[Tuple[str, str]] = [
    ("volume_name", "TEXT"),
    ("patient_id", "TEXT"),
    ("visit", "TEXT"),
    ("reconstruction", "INTEGER"),
    ("sex", "TEXT"),
    ("age", "INTEGER"),
    ("manufacturer", "TEXT"),
    ("scanner", "TEXT"),
    ("series_description", "TEXT"),
    ("kernel", "TEXT"),
    ("n_slices", "INTEGER"),
    ("rows", "INTEGER"),
    ("columns", "INTEGER"),
    ("xy_spacing", "REAL"),
    ("z_spacing", "REAL"),
    ("study_date", "TEXT"),
    ("clinical_information", "TEXT"),
    ("technique", "TEXT"),
    ("findings", "TEXT"),
    ("impressions", "TEXT"),
]


def _str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _int(value: Any) -> Optional[int]:
    text = _str(value)
    if text is None:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _float(value: Any) -> Optional[float]:
    text = _str(value)
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_age(value: Any) -> Optional[int]:
    text = _str(value)
    if text is None:
        return None
    digits = "".join(ch for ch in text if ch.isdigit())
    return int(digits) if digits else None


def parse_xy_spacing(value: Any) -> Optional[float]:
    text = _str(value)
    if text is None:
        return None
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple)) and parsed:
            return float(parsed[0])
        return float(parsed)
    except (SyntaxError, ValueError, TypeError):
        return _float(text)


def parse_volume_name(volume_name: str) -> Tuple[str, Optional[str], Optional[int]]:
    stem = volume_name
    if stem.lower().endswith(".nii.gz"):
        stem = stem[:-7]
    parts = stem.split("_")
    if len(parts) >= 4:
        patient_id = f"{parts[0]}_{parts[1]}"
        visit = parts[2]
        reconstruction = _int(parts[3])
        return patient_id, visit, reconstruction
    return stem, None, None


def load_metadata(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            volume_name = _str(row.get("VolumeName"))
            if not volume_name:
                continue
            out[volume_name] = {
                "sex": _str(row.get("PatientSex")),
                "age": parse_age(row.get("PatientAge")),
                "manufacturer": _str(row.get("Manufacturer")),
                "scanner": _str(row.get("ManufacturerModelName")),
                "series_description": _str(row.get("SeriesDescription")),
                "kernel": _str(row.get("ConvolutionKernel")),
                "n_slices": _int(row.get("NumberofSlices")),
                "rows": _int(row.get("Rows")),
                "columns": _int(row.get("Columns")),
                "xy_spacing": parse_xy_spacing(row.get("XYSpacing")),
                "z_spacing": _float(row.get("ZSpacing")),
                "study_date": _str(row.get("StudyDate")),
            }
    return out


def iter_rows(
    metadata: Dict[str, Dict[str, Any]], reports_path: Path
) -> Iterable[Tuple]:
    missing_meta = 0
    with reports_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            volume_name = _str(row.get("VolumeName"))
            if not volume_name:
                continue
            meta = metadata.get(volume_name)
            if meta is None:
                missing_meta += 1
                continue
            patient_id, visit, reconstruction = parse_volume_name(volume_name)
            yield (
                volume_name,
                patient_id,
                visit,
                reconstruction,
                meta["sex"],
                meta["age"],
                meta["manufacturer"],
                meta["scanner"],
                meta["series_description"],
                meta["kernel"],
                meta["n_slices"],
                meta["rows"],
                meta["columns"],
                meta["xy_spacing"],
                meta["z_spacing"],
                meta["study_date"],
                _str(row.get("ClinicalInformation_EN")),
                _str(row.get("Technique_EN")),
                _str(row.get("Findings_EN")),
                _str(row.get("Impressions_EN")),
            )
    if missing_meta:
        print(f"Skipped {missing_meta} report rows with no matching metadata")


def create_schema(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute(f'DROP TABLE IF EXISTS "{TABLE_NAME}"')
    defs = ", ".join(f'"{name}" {sql_type}' for name, sql_type in COLUMNS)
    cur.execute(f'CREATE TABLE "{TABLE_NAME}" ({defs})')
    conn.commit()


def create_indexes(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    for col in (
        "volume_name",
        "patient_id",
        "sex",
        "manufacturer",
        "scanner",
        "series_description",
        "kernel",
    ):
        cur.execute(
            f'CREATE INDEX IF NOT EXISTS "idx_{TABLE_NAME}_{col}" '
            f'ON "{TABLE_NAME}"("{col}")'
        )
    conn.commit()


def import_csv_to_sqlite(
    reports_path: Path,
    metadata_path: Path,
    db_path: Path,
    batch_size: int,
) -> None:
    start = time.time()
    metadata = load_metadata(metadata_path)
    col_names = [name for name, _ in COLUMNS]
    rows = list(iter_rows(metadata, reports_path))

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        create_schema(conn)

        placeholders = ", ".join("?" for _ in col_names)
        quoted = ", ".join(f'"{c}"' for c in col_names)
        insert_sql = f'INSERT INTO "{TABLE_NAME}"({quoted}) VALUES ({placeholders})'
        cur = conn.cursor()
        for i in range(0, len(rows), batch_size):
            cur.executemany(insert_sql, rows[i : i + batch_size])
        conn.commit()
        create_indexes(conn)
    finally:
        conn.close()

    elapsed = time.time() - start
    print(f"Imported {len(rows)} rows into: {db_path}")
    print(f"Table: {TABLE_NAME}")
    print(f"Done in {elapsed:.1f}s")
    print("\nExample queries:")
    print(
        f'  SELECT volume_name, sex, age, scanner FROM {TABLE_NAME} '
        "WHERE sex = 'F' LIMIT 10;"
    )
    print(
        f"  SELECT volume_name, impressions FROM {TABLE_NAME} "
        "WHERE findings LIKE '%adrenal%' LIMIT 10;"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import CT-RATE train reports and metadata into SQLite."
    )
    parser.add_argument(
        "--reports",
        default=str(DEFAULT_REPORTS),
        help="Path to ct_rate_train_reports.csv",
    )
    parser.add_argument(
        "--metadata",
        default=str(DEFAULT_METADATA),
        help="Path to ct_rate_train_metadata.csv",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB),
        help="Output SQLite database path",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Insert batch size",
    )
    args = parser.parse_args()

    reports_path = Path(args.reports).resolve()
    metadata_path = Path(args.metadata).resolve()
    db_path = Path(args.db).resolve()
    if not reports_path.exists():
        raise FileNotFoundError(f"Reports CSV not found: {reports_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")

    import_csv_to_sqlite(
        reports_path=reports_path,
        metadata_path=metadata_path,
        db_path=db_path,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
