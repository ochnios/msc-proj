#!/usr/bin/env python3
"""
Import a multiline CSV file into SQLite and create practical search indexes.

Features:
- Handles quoted multiline fields safely (e.g., long report text).
- Infers SQLite column types (INTEGER, REAL, TEXT) from sampled rows.
- Stores a column mapping table (original CSV names -> SQL-safe names).
- Creates regular indexes for common filter columns when present.
- Creates an FTS5 index for report-style free text search.
"""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


INTEGER_RE = re.compile(r"^[+-]?\d+$")
REAL_RE = re.compile(
    r"^[+-]?((\d+\.\d*)|(\.\d+)|(\d+))(?:[eE][+-]?\d+)?$"
)
NON_IDENTIFIER_RE = re.compile(r"[^a-zA-Z0-9_]+")


def normalize_column_name(name: str) -> str:
    """Convert arbitrary CSV column names to SQL-safe snake_case."""
    normalized = name.strip().lower()
    normalized = normalized.replace("%", " percent ")
    normalized = normalized.replace("#", " number ")
    normalized = NON_IDENTIFIER_RE.sub("_", normalized)
    normalized = normalized.strip("_")
    if not normalized:
        normalized = "column"
    if normalized[0].isdigit():
        normalized = f"c_{normalized}"
    return normalized


def make_unique_names(original_names: Sequence[str]) -> Dict[str, str]:
    """Return mapping from original names to unique SQL-safe names."""
    result: Dict[str, str] = {}
    seen: Dict[str, int] = {}
    for name in original_names:
        base = normalize_column_name(name)
        count = seen.get(base, 0)
        if count == 0:
            unique = base
        else:
            unique = f"{base}_{count}"
        seen[base] = count + 1
        result[name] = unique
    return result


def classify_value(value: str) -> str:
    """Classify a single CSV value as integer, real or text."""
    v = value.strip()
    if v == "":
        return "empty"

    # Keep vector-like metadata as text.
    if v.startswith("[") or v.startswith("("):
        return "text"

    if INTEGER_RE.fullmatch(v):
        return "integer"
    if REAL_RE.fullmatch(v):
        return "real"
    return "text"


def infer_column_types(
    csv_path: Path, sample_rows: int, original_columns: Sequence[str]
) -> Dict[str, str]:
    """
    Infer SQLite type for each CSV column.
    Rules:
    - all non-empty numeric integers => INTEGER
    - numeric mix of integers/reals => REAL
    - any text-like value => TEXT
    """
    observed: Dict[str, set] = {name: set() for name in original_columns}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            for col in original_columns:
                observed[col].add(classify_value(row.get(col, "")))
            if i + 1 >= sample_rows:
                break

    inferred: Dict[str, str] = {}
    for col in original_columns:
        kinds = observed[col] - {"empty"}
        if not kinds:
            inferred[col] = "TEXT"
        elif "text" in kinds:
            inferred[col] = "TEXT"
        elif kinds <= {"integer"}:
            inferred[col] = "INTEGER"
        else:
            inferred[col] = "REAL"
    return inferred


def create_schema(
    conn: sqlite3.Connection,
    table_name: str,
    column_map: Dict[str, str],
    type_map: Dict[str, str],
) -> None:
    cur = conn.cursor()
    cur.execute(f'DROP TABLE IF EXISTS "{table_name}"')
    cur.execute("DROP TABLE IF EXISTS column_map")

    definitions = []
    for original, sql_name in column_map.items():
        sql_type = type_map[original]
        definitions.append(f'"{sql_name}" {sql_type}')
    create_sql = f'CREATE TABLE "{table_name}" ({", ".join(definitions)})'
    cur.execute(create_sql)

    cur.execute(
        """
        CREATE TABLE column_map (
            original_name TEXT PRIMARY KEY,
            sql_name TEXT NOT NULL,
            sql_type TEXT NOT NULL
        )
        """
    )
    cur.executemany(
        "INSERT INTO column_map(original_name, sql_name, sql_type) VALUES (?, ?, ?)",
        [(orig, sql_name, type_map[orig]) for orig, sql_name in column_map.items()],
    )
    conn.commit()


def coerce(value: str, target_type: str):
    """Convert CSV string value to suitable Python value for SQLite."""
    v = value.strip()
    if v == "":
        return None
    if target_type == "INTEGER":
        try:
            return int(v)
        except ValueError:
            return None
    if target_type == "REAL":
        try:
            return float(v)
        except ValueError:
            return None
    return value


def iter_insert_rows(
    csv_path: Path,
    original_columns: Sequence[str],
    type_map: Dict[str, str],
) -> Iterable[Tuple]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            values = []
            for col in original_columns:
                values.append(coerce(row.get(col, ""), type_map[col]))
            yield tuple(values)


def create_regular_indexes(
    conn: sqlite3.Connection,
    table_name: str,
    column_map: Dict[str, str],
) -> None:
    """Create regular B-tree indexes for common filter columns if present."""
    preferred_original = [
        "BDMAP ID",
        "sex",
        "age",
        "scanner",
        "contrast",
        "number of liver lesion instances",
        "number of pancreatic lesion instances",
        "number of kidney lesion instances",
        "number of colon lesion instances",
    ]
    cur = conn.cursor()
    for original in preferred_original:
        if original in column_map:
            col = column_map[original]
            idx = f"idx_{table_name}_{col}"
            cur.execute(
                f'CREATE INDEX IF NOT EXISTS "{idx}" ON "{table_name}"("{col}")'
            )
    conn.commit()


def create_fts_index(
    conn: sqlite3.Connection,
    table_name: str,
    column_map: Dict[str, str],
) -> List[str]:
    """
    Build FTS5 index over report text columns.
    Returns SQL-safe column names actually included in FTS.
    """
    fts_candidates = [
        "radiologist note",
        "structured report",
        "narrative report",
        "fusion structured report",
        "fusion narrative report",
    ]
    fts_cols = [column_map[c] for c in fts_candidates if c in column_map]

    if not fts_cols:
        return []

    cur = conn.cursor()
    cur.execute(f'DROP TABLE IF EXISTS "{table_name}_fts"')

    fts_def = ", ".join([f'"{c}"' for c in fts_cols])
    cur.execute(
        f"""
        CREATE VIRTUAL TABLE "{table_name}_fts"
        USING fts5(
            {fts_def},
            content="{table_name}",
            content_rowid="rowid"
        )
        """
    )

    select_cols = ", ".join([f't."{c}"' for c in fts_cols])
    insert_cols = ", ".join([f'"{c}"' for c in fts_cols])
    cur.execute(
        f"""
        INSERT INTO "{table_name}_fts"(rowid, {insert_cols})
        SELECT t.rowid, {select_cols}
        FROM "{table_name}" t
        """
    )
    conn.commit()
    return fts_cols


def import_csv_to_sqlite(
    csv_path: Path,
    sqlite_path: Path,
    table_name: str,
    sample_rows: int,
    batch_size: int,
) -> None:
    start = time.time()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
    if not header:
        raise ValueError("CSV header is empty.")

    column_map = make_unique_names(header)
    type_map = infer_column_types(csv_path, sample_rows=sample_rows, original_columns=header)

    conn = sqlite3.connect(str(sqlite_path))
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA temp_store = MEMORY")

        create_schema(conn, table_name, column_map, type_map)

        sql_columns = [column_map[c] for c in header]
        placeholders = ", ".join("?" for _ in sql_columns)
        quoted_cols = ", ".join([f'"{c}"' for c in sql_columns])
        insert_sql = (
            f'INSERT INTO "{table_name}"({quoted_cols}) VALUES ({placeholders})'
        )

        cur = conn.cursor()
        batch: List[Tuple] = []
        rows_inserted = 0
        for row_tuple in iter_insert_rows(csv_path, header, type_map):
            batch.append(row_tuple)
            if len(batch) >= batch_size:
                cur.executemany(insert_sql, batch)
                conn.commit()
                rows_inserted += len(batch)
                batch.clear()

        if batch:
            cur.executemany(insert_sql, batch)
            conn.commit()
            rows_inserted += len(batch)

        create_regular_indexes(conn, table_name, column_map)
        fts_cols = create_fts_index(conn, table_name, column_map)

    finally:
        conn.close()

    elapsed = time.time() - start
    print(f"Imported {rows_inserted} rows into: {sqlite_path}")
    print(f"Main table: {table_name}")
    print("Column mapping table: column_map")
    if fts_cols:
        print(f"FTS table: {table_name}_fts")
        print("FTS columns:", ", ".join(fts_cols))
    else:
        print("FTS table: not created (no matching text columns found)")
    print(f"Done in {elapsed:.1f}s")

    print("\nExample queries:")
    print(
        f'  1) SELECT "bdmap_id", "sex", "age" FROM "{table_name}" '
        'WHERE "sex" = "F" AND "age" >= 50 LIMIT 10;'
    )
    if fts_cols:
        print(
            f'  2) SELECT t."bdmap_id", t."largest_liver_lesion_diameter_cm" '
            f'FROM "{table_name}" t '
            f'JOIN "{table_name}_fts" f ON f.rowid = t.rowid '
            "WHERE f MATCH 'hypoattenuating AND segment AND liver' LIMIT 20;"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import multiline CSV into SQLite with FTS index."
    )
    parser.add_argument(
        "--csv",
        default="data/AbdomenAtlas3.0MiniWithMeta.csv",
        help="Path to source CSV file.",
    )
    parser.add_argument(
        "--db",
        default="abdomen_atlas.db",
        help="Path to output SQLite database.",
    )
    parser.add_argument(
        "--table",
        default="abdomen_atlas",
        help="Destination SQLite table name.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=5000,
        help="Rows sampled for type inference.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="Batch size for inserts.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    csv_path = Path(args.csv).resolve()
    db_path = Path(args.db).resolve()

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    import_csv_to_sqlite(
        csv_path=csv_path,
        sqlite_path=db_path,
        table_name=args.table,
        sample_rows=args.sample_rows,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
