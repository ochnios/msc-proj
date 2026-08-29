#!/usr/bin/env python3
"""
Screen selected CT-RATE reports with an OpenAI model and save the structured
adrenal-lesion screening result alongside relevant scan metadata.

The SQL predicate below is deliberately a source-level constant so that the
cohort definition is visible and reviewable in version control.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DB = SCRIPT_DIR / "data" / "ct_rate.db"
DEFAULT_OUTPUT_DB = SCRIPT_DIR / "data" / "ct_rate_adrenal_screening.db"
DEFAULT_PROMPT = SCRIPT_DIR / "case_selection_prompt.txt"
DEFAULT_MODEL = "gpt-5.6-luna"

SOURCE_TABLE = "ct_rate"
OUTPUT_TABLE = "adrenal_screening"
PROMPT_CACHE_KEY = "ct-rate-adrenal-screening"
# Edit this constant to change the source cohort. It is intentionally not a CLI
# argument because arbitrary SQL predicates should receive code review.
SELECTION_WHERE = (
    """impressions like '%adrenal%' and (findings like '%mm%' or findings like '%cm%')
	and (
		(manufacturer = 'Philips' and scanner = 'iCT 256' and series_description is null and kernel = 'B') 
		or (manufacturer = 'Siemens Healthineers' and scanner = 'SOMATOM go.All' and kernel like '%Br40%') 
		or (manufacturer = 'Philips' and scanner = 'Brilliance Big Bore' and series_description like '%MEDIASTEN%' and kernel = 'A')
	)"""
)

SOURCE_COLUMNS = (
    "volume_name",
    "sex",
    "age",
    "n_slices",
    "rows",
    "columns",
    "xy_spacing",
    "z_spacing",
    "findings",
    "impressions",
)

OUTPUT_COLUMNS: Sequence[Tuple[str, str]] = (
    ("volume_name", "TEXT PRIMARY KEY"),
    ("sex", "TEXT"),
    ("age", "INTEGER"),
    ("n_slices", "INTEGER"),
    ("rows", "INTEGER"),
    ("columns", "INTEGER"),
    ("xy_spacing", "REAL"),
    ("z_spacing", "REAL"),
    ("laterality", "TEXT"),
    ("focal_lesion", "INTEGER"),
    ("max_dim_mm", "REAL"),
    ("dims_reported", "INTEGER"),
    ("dims_under_20_mm", "INTEGER"),
    ("kind", "TEXT"),
    ("hu", "REAL"),
    ("evidence", "TEXT NOT NULL"),
    ("recommendation_level", "TEXT NOT NULL"),
    ("recommendation", "TEXT NOT NULL"),
    ("qualified", "INTEGER NOT NULL"),
)

LATERALITY_VALUES = ("left", "right", "bilateral", "unknown")
FOCAL_LESION_VALUES = ("yes", "no", "unknown")
KIND_VALUES = ("hypo", "hyper", "iso", "unknown")
RECOMMENDATION_LEVEL_VALUES = ("very_high", "high", "medium", "low")
QUALIFYING_LATERALITY = ("left", "right")
QUALIFYING_KIND = ("hypo", "hyper", "iso")
MAX_EVIDENCE_SNIPPETS = 3
SIZE_LIMIT_MM = 20

SCREENING_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "laterality": {"type": "string", "enum": list(LATERALITY_VALUES)},
        "focal_lesion": {"type": "string", "enum": list(FOCAL_LESION_VALUES)},
        "max_dim_mm": {"type": ["number", "null"]},
        "kind": {"type": "string", "enum": list(KIND_VALUES)},
        "hu": {
            "anyOf": [
                {"type": "number"},
                {"type": "string", "enum": ["unknown"]},
            ]
        },
        "evidence": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": MAX_EVIDENCE_SNIPPETS,
        },
        "recommendation_level": {
            "type": "string",
            "enum": list(RECOMMENDATION_LEVEL_VALUES),
        },
        "recommendation": {"type": "string"},
    },
    "required": [
        "laterality",
        "focal_lesion",
        "max_dim_mm",
        "kind",
        "hu",
        "evidence",
        "recommendation_level",
        "recommendation",
    ],
    "additionalProperties": False,
}


def cached_messages(
    prompt: str, findings: Optional[str], impressions: Optional[str]
) -> List[Dict[str, Any]]:
    """Build a fixed cached prompt and a report-specific user message."""
    report = f"FINDINGS:\n{findings or ''}\n\nIMPRESSION:\n{impressions or ''}"
    return [
        {
            "role": "developer",
            "content": [
                {
                    "type": "text",
                    "text": prompt,
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }
            ],
        },
        {"role": "user", "content": report},
    ]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _none_if_unknown(value: str) -> Optional[str]:
    return None if value == "unknown" else value


def _yes_no_to_sql(value: str) -> Optional[int]:
    if value == "yes":
        return 1
    if value == "no":
        return 0
    return None


def validate_result(result: Any) -> Dict[str, Any]:
    """Validate the compact model response before it becomes a database row."""
    if not isinstance(result, dict):
        raise ValueError("Model response must be a JSON object")
    if set(result) != set(SCREENING_JSON_SCHEMA["required"]):
        raise ValueError("Model response does not match the required top-level schema")
    if result["laterality"] not in LATERALITY_VALUES:
        raise ValueError("Invalid laterality")
    if result["focal_lesion"] not in FOCAL_LESION_VALUES:
        raise ValueError("Invalid focal_lesion")
    if result["max_dim_mm"] is not None and not _is_number(result["max_dim_mm"]):
        raise ValueError("max_dim_mm must be a number or null")
    if result["kind"] not in KIND_VALUES:
        raise ValueError("Invalid kind")
    if result["hu"] != "unknown" and not _is_number(result["hu"]):
        raise ValueError('hu must be a number or "unknown"')
    if (
        not isinstance(result["evidence"], list)
        or len(result["evidence"]) > MAX_EVIDENCE_SNIPPETS
        or not all(isinstance(item, str) for item in result["evidence"])
    ):
        raise ValueError("Invalid evidence")
    if result["recommendation_level"] not in RECOMMENDATION_LEVEL_VALUES:
        raise ValueError("Invalid recommendation_level")
    if not isinstance(result["recommendation"], str):
        raise ValueError("recommendation must be a string")
    return result


def is_qualified(result: Mapping[str, Any]) -> bool:
    """Compute inclusion deterministically rather than trusting the model."""
    max_dim_mm = result["max_dim_mm"]
    return (
        result["laterality"] in QUALIFYING_LATERALITY
        and result["focal_lesion"] == "yes"
        and _is_number(max_dim_mm)
        and max_dim_mm <= SIZE_LIMIT_MM
        and result["kind"] in QUALIFYING_KIND
    )


def create_schema(conn: sqlite3.Connection) -> None:
    """Create the result schema without migrating incompatible existing tables."""
    definitions = ", ".join(f'"{name}" {sql_type}' for name, sql_type in OUTPUT_COLUMNS)
    expected_columns = [name for name, _ in OUTPUT_COLUMNS]
    current_columns = [
        row[1] for row in conn.execute(f'PRAGMA table_info("{OUTPUT_TABLE}")')
    ]
    if current_columns and current_columns != expected_columns:
        raise RuntimeError(
            f'Existing table "{OUTPUT_TABLE}" has an incompatible schema. '
            "Delete the output database and rerun the screening."
        )
    if not current_columns:
        conn.execute(f'CREATE TABLE "{OUTPUT_TABLE}" ({definitions})')

    conn.execute(
        f'CREATE INDEX IF NOT EXISTS "idx_{OUTPUT_TABLE}_laterality" '
        f'ON "{OUTPUT_TABLE}"("laterality")'
    )
    conn.execute(
        f'CREATE INDEX IF NOT EXISTS "idx_{OUTPUT_TABLE}_qualified" '
        f'ON "{OUTPUT_TABLE}"("qualified")'
    )
    conn.commit()


def selected_source_rows(source_db: Path, output_conn: sqlite3.Connection) -> Iterable[sqlite3.Row]:
    """Yield source rows absent from the completed-results table."""
    source_conn = sqlite3.connect(str(source_db))
    source_conn.row_factory = sqlite3.Row
    try:
        columns = {
            row[1]
            for row in source_conn.execute(f'PRAGMA table_info("{SOURCE_TABLE}")')
        }
        missing = set(SOURCE_COLUMNS) - columns
        if missing:
            raise ValueError(
                f'Source table "{SOURCE_TABLE}" is missing columns: {", ".join(sorted(missing))}'
            )
        completed = {
            row[0]
            for row in output_conn.execute(
                f'SELECT volume_name FROM "{OUTPUT_TABLE}"'
            )
        }
        query = (
            f'SELECT {", ".join(SOURCE_COLUMNS)} FROM "{SOURCE_TABLE}" '
            f"WHERE ({SELECTION_WHERE}) ORDER BY volume_name"
        )
        for row in source_conn.execute(query):
            if row["volume_name"] not in completed:
                yield row
    finally:
        source_conn.close()


def count_selected_rows(source_db: Path) -> int:
    conn = sqlite3.connect(str(source_db))
    try:
        return int(
            conn.execute(
                f'SELECT COUNT(*) FROM "{SOURCE_TABLE}" WHERE ({SELECTION_WHERE})'
            ).fetchone()[0]
        )
    finally:
        conn.close()


def create_openai_client() -> Any:
    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY must be set before running this script")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError(
            "The OpenAI SDK is required. Install dependencies from requirements.txt."
        ) from exc
    return OpenAI()


def screen_report(
    client: Any, model: str, messages: List[Dict[str, Any]]
) -> Tuple[Dict[str, Any], Dict[str, int], str]:
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        prompt_cache_key=PROMPT_CACHE_KEY,
        prompt_cache_options={"mode": "explicit"},
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Model returned no JSON content")
    usage = getattr(response, "usage", None)
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    tokens = {
        "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        "cached_tokens": int(getattr(prompt_details, "cached_tokens", 0) or 0),
        "cache_write_tokens": int(
            getattr(prompt_details, "cache_write_tokens", 0) or 0
        ),
    }
    return validate_result(json.loads(content)), tokens, content


def row_for_insert(
    source: Mapping[str, Any],
    result: Mapping[str, Any],
) -> Tuple[Any, ...]:
    max_dim_mm = result["max_dim_mm"]
    dims_reported = 1 if _is_number(max_dim_mm) else None
    dims_under_20_mm = (
        None if dims_reported is None else int(max_dim_mm <= SIZE_LIMIT_MM)
    )
    return (
        *(source[column] for column in SOURCE_COLUMNS[:-2]),
        _none_if_unknown(result["laterality"]),
        _yes_no_to_sql(result["focal_lesion"]),
        max_dim_mm,
        dims_reported,
        dims_under_20_mm,
        _none_if_unknown(result["kind"]),
        None if result["hu"] == "unknown" else result["hu"],
        json.dumps(result["evidence"], ensure_ascii=False),
        result["recommendation_level"],
        result["recommendation"],
        int(is_qualified(result)),
    )


def load_model_outputs(raw_output_file: Path) -> Dict[str, Any]:
    if not raw_output_file.exists():
        return {}
    try:
        data = json.loads(raw_output_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Raw-output JSON file is invalid: {raw_output_file}"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"Raw-output JSON file must contain an object: {raw_output_file}"
        )
    return data


def write_model_output(
    raw_output_file: Path,
    outputs: Dict[str, Any],
    volume_name: str,
    raw_json: str,
) -> None:
    """Add one response to the combined raw-output JSON atomically."""
    outputs[volume_name] = json.loads(raw_json)
    raw_output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = raw_output_file.with_suffix(raw_output_file.suffix + ".tmp")
    temporary_file.write_text(
        json.dumps(outputs, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_file.replace(raw_output_file)


def insert_result(conn: sqlite3.Connection, row: Tuple[Any, ...]) -> None:
    columns = ", ".join(f'"{name}"' for name, _ in OUTPUT_COLUMNS)
    placeholders = ", ".join("?" for _ in OUTPUT_COLUMNS)
    conn.execute(
        f'INSERT INTO "{OUTPUT_TABLE}" ({columns}) VALUES ({placeholders})',
        row,
    )
    conn.commit()


def run_screening(
    input_db: Path,
    output_db: Path,
    prompt_path: Path,
    model: str = DEFAULT_MODEL,
    delay_seconds: float = 0.0,
    limit: Optional[int] = None,
    raw_output_file: Optional[Path] = None,
    client: Any = None,
) -> Dict[str, int]:
    if not input_db.is_file():
        raise FileNotFoundError(f"Input SQLite database not found: {input_db}")
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {prompt_path}")
    if delay_seconds < 0:
        raise ValueError("--delay-seconds cannot be negative")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")

    prompt = prompt_path.read_text(encoding="utf-8")
    output_db.parent.mkdir(parents=True, exist_ok=True)
    if raw_output_file is None:
        raw_output_file = output_db.parent / f"{output_db.stem}.json"
    raw_outputs = load_model_outputs(raw_output_file)
    counts = {
        "selected": count_selected_rows(input_db),
        "skipped": 0,
        "completed": 0,
        "failed": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "cache_write_tokens": 0,
    }

    conn = sqlite3.connect(str(output_db))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        create_schema(conn)
        rows = list(selected_source_rows(input_db, conn))
        counts["skipped"] = counts["selected"] - len(rows)
        if limit is not None:
            rows = rows[:limit]
        if rows and client is None:
            client = create_openai_client()
        logging.info(
            "Selected %d reports; skipped %d completed reports; processing %d.",
            counts["selected"],
            counts["skipped"],
            len(rows),
        )
        for index, source in enumerate(rows, start=1):
            logging.info(
                "Progress %d/%d: screening %s",
                index,
                len(rows),
                source["volume_name"],
            )
            try:
                messages = cached_messages(
                    prompt, source["findings"], source["impressions"]
                )
                result, usage, raw_json = screen_report(client, model, messages)
                write_model_output(
                    raw_output_file, raw_outputs, source["volume_name"], raw_json
                )
                insert_result(
                    conn,
                    row_for_insert(source, result),
                )
                counts["completed"] += 1
                for token_type, value in usage.items():
                    counts[token_type] += value
                logging.info(
                    "Progress %d/%d complete; qualified=%s; request tokens: input=%d, output=%d, "
                    "total=%d; cached=%d; cache-write=%d; cumulative total=%d.",
                    index,
                    len(rows),
                    is_qualified(result),
                    usage["input_tokens"],
                    usage["output_tokens"],
                    usage["total_tokens"],
                    usage["cached_tokens"],
                    usage["cache_write_tokens"],
                    counts["total_tokens"],
                )
            except Exception:
                counts["failed"] += 1
                logging.exception("Failed to screen volume %s", source["volume_name"])
            if delay_seconds:
                time.sleep(delay_seconds)
    finally:
        conn.close()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Screen selected CT-RATE reports with an OpenAI model."
    )
    parser.add_argument("--input-db", default=str(DEFAULT_INPUT_DB))
    parser.add_argument("--output-db", default=str(DEFAULT_OUTPUT_DB))
    parser.add_argument("--prompt", default=str(DEFAULT_PROMPT))
    parser.add_argument(
        "--raw-output-file",
        help="Combined JSON file containing raw model responses keyed by volume name.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0.0,
        help="Delay between model requests (default: 0).",
    )
    parser.add_argument(
        "--limit", type=int, help="Process at most this many not-yet-completed reports."
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    counts = run_screening(
        input_db=Path(args.input_db).resolve(),
        output_db=Path(args.output_db).resolve(),
        prompt_path=Path(args.prompt).resolve(),
        model=args.model,
        delay_seconds=args.delay_seconds,
        limit=args.limit,
        raw_output_file=(
            Path(args.raw_output_file).resolve() if args.raw_output_file else None
        ),
    )
    print(
        "Selected: {selected}; skipped: {skipped}; completed: {completed}; "
        "failed: {failed}; input tokens: {input_tokens}; output tokens: "
        "{output_tokens}; total tokens: {total_tokens}; cached tokens: "
        "{cached_tokens}; cache-write tokens: {cache_write_tokens}".format(**counts)
    )


if __name__ == "__main__":
    main()
