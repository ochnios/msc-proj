#!/usr/bin/env python3
"""
Import AMOS-MM report JSON into a single SQLite table.

Stores findings and impression as JSON text, plus image path and scan metadata.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_JSON = SCRIPT_DIR / "data" / "report_generation_train_val.json"
DEFAULT_DB = SCRIPT_DIR / "amos_mm.db"

TABLE_NAME = "amos_mm"
SPLIT_KEYS = ("training", "validation", "testing")

COLUMNS: List[Tuple[str, str]] = [
    ("case_id", "TEXT"),
    ("split", "TEXT"),
    ("image", "TEXT"),
    ("site", "TEXT"),
    ("scanner", "TEXT"),
    ("shape", "TEXT"),
    ("spacing", "TEXT"),
    ("findings", "TEXT"),
    ("impression", "TEXT"),
]


def case_id_from_image(image: str) -> str:
    name = Path(image).name
    if name.lower().endswith(".nii.gz"):
        return name[:-7]
    return Path(name).stem


def dumps_json(value: Any) -> Optional[str]:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def iter_rows(data: dict) -> Iterable[Tuple]:
    for split in SPLIT_KEYS:
        items = data.get(split) or []
        for item in items:
            image = item.get("image") or ""
            meta = item.get("meta") or {}
            report = (item.get("labels") or {}).get("report") or {}
            yield (
                case_id_from_image(image),
                split,
                image or None,
                meta.get("site"),
                meta.get("scanner"),
                dumps_json(meta.get("shape")),
                dumps_json(meta.get("spacing")),
                dumps_json(report.get("findings")),
                dumps_json(report.get("impression")),
            )


def create_schema(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute(f'DROP TABLE IF EXISTS "{TABLE_NAME}"')
    defs = ", ".join(f'"{name}" {sql_type}' for name, sql_type in COLUMNS)
    cur.execute(f'CREATE TABLE "{TABLE_NAME}" ({defs})')
    conn.commit()


def create_indexes(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    for col in ("case_id", "split", "site", "scanner"):
        cur.execute(
            f'CREATE INDEX IF NOT EXISTS "idx_{TABLE_NAME}_{col}" '
            f'ON "{TABLE_NAME}"("{col}")'
        )
    conn.commit()


def import_json_to_sqlite(json_path: Path, db_path: Path, batch_size: int) -> None:
    start = time.time()
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    col_names = [name for name, _ in COLUMNS]
    rows = list(iter_rows(data))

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
        f'  SELECT case_id, site, scanner FROM {TABLE_NAME} '
        'WHERE split = "validation" LIMIT 10;'
    )
    print(
        f"  SELECT case_id, json_extract(findings, '$.abdomen') "
        f"FROM {TABLE_NAME} WHERE case_id = 'amos_5000';"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import AMOS-MM report JSON into SQLite."
    )
    parser.add_argument(
        "--json",
        default=str(DEFAULT_JSON),
        help="Path to report_generation_train_val.json",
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

    json_path = Path(args.json).resolve()
    db_path = Path(args.db).resolve()
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")

    import_json_to_sqlite(json_path, db_path, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
