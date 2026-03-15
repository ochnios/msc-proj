#!/usr/bin/env python3
"""
Import Merlin dataset into SQLite by combining metadata and reports CSVs.

- Reads merlin_metadata.csv (comma-delimited) and merlin_reports_final.csv
  (semicolon-delimited, with quoted multiline Findings).
- Joins on study id (inner join: only studies present in both).
- Creates one table with indexes and FTS5 on Findings for search.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


TABLE_NAME = "merlin"
FTS_TABLE = "merlin_fts"

# Column order and types for the merged table (SQL-safe names).
COLUMNS: List[Tuple[str, str]] = [
    ("study_id", "TEXT"),
    ("age", "REAL"),
    ("gender", "TEXT"),
    ("race", "TEXT"),
    ("contrast", "TEXT"),
    ("manufacturer", "TEXT"),
    ("manufacturermodelname", "TEXT"),
    ("kvp", "REAL"),
    ("slicethickness", "REAL"),
    ("xraytubecurrent", "REAL"),
    ("phase", "TEXT"),
    ("findings", "TEXT"),
    ("split", "TEXT"),
    ("few_shot", "TEXT"),
]


def load_metadata(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load metadata CSV; return dict keyed by study id."""
    out: Dict[str, Dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=",")
        for row in reader:
            sid = (row.get("study id") or "").strip()
            if not sid:
                continue
            out[sid] = {
                "study_id": sid,
                "age": _float(row.get("Age")),
                "gender": _str(row.get("Gender")),
                "race": _str(row.get("Race")),
                "contrast": _str(row.get("contrast")),
                "manufacturer": _str(row.get("manufacturer")),
                "manufacturermodelname": _str(row.get("manufacturermodelname")),
                "kvp": _float(row.get("kvp")),
                "slicethickness": _float(row.get("slicethickness")),
                "xraytubecurrent": _float(row.get("xraytubecurrent")),
                "phase": _str(row.get("phase")),
            }
    return out


def _str(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    return s if s else None


def _float(v: Any) -> Optional[float]:
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def iter_reports(csv_path: Path):
    """Yield (study_id, findings, split, few_shot) from semicolon-delimited CSV."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            sid = (row.get("study id") or "").strip()
            if not sid:
                continue
            findings = _str(row.get("Findings"))
            split = _str(row.get("Split"))
            few_shot = _str(row.get("Few Shot"))
            yield sid, findings, split, few_shot


def merged_rows(
    metadata_path: Path, reports_path: Path
) -> Tuple[List[str], List[Tuple]]:
    """
    Load both CSVs and merge on study id (inner join).
    Returns (column_names, list of row tuples).
    """
    meta = load_metadata(metadata_path)
    col_names = [c[0] for c in COLUMNS]
    rows: List[Tuple] = []

    for sid, findings, split, few_shot in iter_reports(reports_path):
        m = meta.get(sid)
        if m is None:
            continue
        row = (
            m["study_id"],
            m["age"],
            m["gender"],
            m["race"],
            m["contrast"],
            m["manufacturer"],
            m["manufacturermodelname"],
            m["kvp"],
            m["slicethickness"],
            m["xraytubecurrent"],
            m["phase"],
            findings,
            split,
            few_shot,
        )
        rows.append(row)

    return col_names, rows


def create_schema(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute(f'DROP TABLE IF EXISTS "{FTS_TABLE}"')
    cur.execute(f'DROP TABLE IF EXISTS "{TABLE_NAME}"')

    defs = ", ".join([f'"{c}" {t}' for c, t in COLUMNS])
    cur.execute(f'CREATE TABLE "{TABLE_NAME}" ({defs})')
    conn.commit()


def create_indexes(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    index_cols = [
        "study_id",
        "gender",
        "race",
        "contrast",
        "phase",
        "split",
        "few_shot",
        "manufacturer",
    ]
    for col in index_cols:
        cur.execute(
            f'CREATE INDEX IF NOT EXISTS "idx_merlin_{col}" '
            f'ON "{TABLE_NAME}"("{col}")'
        )
    cur.execute(
        'CREATE INDEX IF NOT EXISTS "idx_merlin_age" ON "merlin"("age")'
    )
    conn.commit()


def create_fts(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute(
        f"""
        CREATE VIRTUAL TABLE "{FTS_TABLE}"
        USING fts5(
            findings,
            content="{TABLE_NAME}",
            content_rowid="rowid"
        )
        """
    )
    cur.execute(
        f"""
        INSERT INTO "{FTS_TABLE}"(rowid, findings)
        SELECT rowid, findings FROM "{TABLE_NAME}"
        """
    )
    conn.commit()


def import_merlin(
    metadata_path: Path,
    reports_path: Path,
    db_path: Path,
    batch_size: int = 2000,
) -> None:
    start = time.time()
    col_names, rows = merged_rows(metadata_path, reports_path)
    inserted = 0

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
            batch = rows[i : i + batch_size]
            cur.executemany(insert_sql, batch)
            inserted += len(batch)
        conn.commit()

        create_indexes(conn)
        create_fts(conn)
    finally:
        conn.close()

    elapsed = time.time() - start
    print(f"Imported {inserted} rows into: {db_path}")
    print(f"Table: {TABLE_NAME}")
    print(f"FTS table: {FTS_TABLE} (column: findings)")
    print(f"Done in {elapsed:.1f}s")
    print("\nExample queries:")
    print('  SELECT study_id, age, gender, phase FROM merlin WHERE split = "test" LIMIT 10;')
    print("  SELECT m.study_id, m.findings FROM merlin m JOIN merlin_fts f ON f.rowid = m.rowid WHERE f MATCH 'liver lesion' LIMIT 5;")


def main() -> None:
    ap = argparse.ArgumentParser(description="Import Merlin metadata + reports into SQLite.")
    ap.add_argument(
        "--metadata",
        default="data/merlin_metadata.csv",
        help="Path to merlin_metadata.csv",
    )
    ap.add_argument(
        "--reports",
        default="data/merlin_reports_final.csv",
        help="Path to merlin_reports_final.csv",
    )
    ap.add_argument(
        "--db",
        default="merlin.db",
        help="Output SQLite database path",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=2000,
        help="Insert batch size",
    )
    args = ap.parse_args()

    meta_path = Path(args.metadata).resolve()
    reports_path = Path(args.reports).resolve()
    db_path = Path(args.db).resolve()

    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {meta_path}")
    if not reports_path.exists():
        raise FileNotFoundError(f"Reports CSV not found: {reports_path}")

    import_merlin(
        metadata_path=meta_path,
        reports_path=reports_path,
        db_path=db_path,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
