"""Local helper for the structured qualitative evaluation of radiomic maps."""

from __future__ import annotations

import argparse
import csv
import json
import webbrowser
from pathlib import Path
from threading import Timer

from flask import Flask, jsonify, request, send_file, send_from_directory

from qualitative_eval_data import (
    APP_DIR,
    CASES,
    FEATURE_BY_ID,
    FEATURE_IDS,
    FEATURES,
    KERNEL_VALUES,
    pairwise_board_path,
)


STATE_PATH = APP_DIR / "state.json"
CSV_PATH = APP_DIR / "results.csv"
ANSWER_OPTIONS = ("tak", "częściowo lub niejednoznacznie", "nie")
CSV_FIELDS = (
    "case_id",
    "side",
    "group",
    "feature",
    "kernel",
    "q1",
    "q2",
    "q3",
    "notes",
)

QUESTIONS = {
    "suspicious": (
        "Czy na mapie cechy przybliżony obszar podejrzany wyróżnia się na tle "
        "pozostałej części nadnercza bardziej niż na oryginalnym obrazie?",
        "Czy lokalizacja i układ przestrzenny wzorców na mapie cechy odpowiadają "
        "różnicom intensywności widocznym na oryginalnym obrazie?",
        "Czy wzorce widoczne na mapie cechy wykazują związek z granicą lub "
        "geometrią maski nadnercza?",
    ),
    "contralateral": (
        "Czy mapa cechy przedstawia wzorzec odróżniający się od pozostałej części "
        "nadnercza mogący sprawiać wrażenie nieprawidłowości?",
        "Czy lokalizacja i układ przestrzenny wzorców na mapie cechy odpowiadają "
        "różnicom intensywności widocznym na oryginalnym obrazie?",
        "Czy wzorce widoczne na mapie cechy wykazują związek z granicą lub "
        "geometrią maski nadnercza?",
    ),
}

DEFAULT_KERNELS = {feature_id: 3 for feature_id in FEATURE_IDS}

app = Flask(__name__)


def empty_answer() -> dict[str, str]:
    return {"q1": "", "q2": "", "q3": "", "notes": ""}


def answer_key(case_id: str, side: str, feature: str) -> str:
    return f"{case_id}|{side}|{feature}"


def default_state() -> dict:
    return {"kernels": dict(DEFAULT_KERNELS), "answers": {}}


def load_state() -> dict:
    if not STATE_PATH.exists():
        return default_state()
    with STATE_PATH.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    kernels = dict(DEFAULT_KERNELS)
    raw_kernels = raw.get("kernels", {})
    for feature_id in FEATURE_IDS:
        kernels[feature_id] = normalize_kernel(raw_kernels.get(feature_id, 3))
    answers = {}
    raw_answers = raw.get("answers", {})
    if isinstance(raw_answers, dict):
        for case in CASES:
            for feature in FEATURES:
                key = answer_key(case["case_id"], case["side"], feature["id"])
                answers[key] = normalize_answer(raw_answers.get(key, {}))
    return {"kernels": kernels, "answers": answers}


def save_state(state: dict) -> None:
    STATE_PATH.write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_csv(state)


def normalize_kernel(value: object) -> int:
    kernel = int(value)
    if kernel not in KERNEL_VALUES:
        raise ValueError(f"Kernel must be one of {KERNEL_VALUES}, got {kernel}")
    return kernel


def normalize_answer(raw: object) -> dict[str, str]:
    answer = empty_answer()
    if not isinstance(raw, dict):
        return answer
    for field in ("q1", "q2", "q3"):
        value = str(raw.get(field, "") or "").strip()
        if value and value not in ANSWER_OPTIONS:
            raise ValueError(f"Invalid answer {value!r} for {field}")
        answer[field] = value
    answer["notes"] = str(raw.get("notes", "") or "")
    return answer


def case_lookup() -> dict[tuple[str, str], dict]:
    return {(case["case_id"], case["side"]): case for case in CASES}


def board_path(case: dict, feature: dict, kernel: int) -> Path:
    return pairwise_board_path(case, feature, kernel)


def write_csv(state: dict) -> None:
    kernels = state["kernels"]
    answers = state["answers"]
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, delimiter=";")
        writer.writeheader()
        for feature in FEATURES:
            for case in CASES:
                key = answer_key(case["case_id"], case["side"], feature["id"])
                answer = answers.get(key, empty_answer())
                writer.writerow(
                    {
                        "case_id": case["case_id"],
                        "side": case["side"],
                        "group": case["group"],
                        "feature": feature["label"],
                        "kernel": kernels[feature["id"]],
                        "q1": answer["q1"],
                        "q2": answer["q2"],
                        "q3": answer["q3"],
                        "notes": answer["notes"].replace("\r\n", "\n").replace("\n", " "),
                    }
                )


def session_payload(state: dict) -> dict:
    answers = {}
    observations = []
    for feature in FEATURES:
        for case in CASES:
            key = answer_key(case["case_id"], case["side"], feature["id"])
            answers[key] = state["answers"].get(key, empty_answer())
            kernel = state["kernels"][feature["id"]]
            observations.append(
                {
                    **case,
                    "group_label": (
                        "podejrzane" if case["group"] == "suspicious" else "przeciwległe"
                    ),
                    "feature_id": feature["id"],
                    "feature_label": feature["label"],
                    "panel": feature["panel"],
                    "kernel": kernel,
                    "board_exists": board_path(case, feature, kernel).exists(),
                }
            )
    return {
        "kernels": state["kernels"],
        "features": [
            {"id": feature["id"], "label": feature["label"], "panel": feature["panel"]}
            for feature in FEATURES
        ],
        "observations": observations,
        "questions": QUESTIONS,
        "answer_options": list(ANSWER_OPTIONS),
        "answers": answers,
        "csv_path": str(CSV_PATH),
        "observation_count": len(observations),
    }


@app.get("/")
def index():
    return send_from_directory(APP_DIR, "qualitative_eval.html")


@app.get("/api/session")
def api_session():
    return jsonify(session_payload(load_state()))


@app.post("/api/kernels")
def api_kernels():
    payload = request.get_json(silent=True) or {}
    state = load_state()
    try:
        state["kernels"] = {
            feature_id: normalize_kernel(payload.get(feature_id, 3))
            for feature_id in FEATURE_IDS
        }
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    save_state(state)
    return jsonify(session_payload(state))


@app.put("/api/answer")
def api_answer():
    payload = request.get_json(silent=True) or {}
    case_id = str(payload.get("case_id", "")).strip()
    side = str(payload.get("side", "")).strip()
    feature = str(payload.get("feature", "")).strip()
    if (case_id, side) not in case_lookup() or feature not in FEATURE_IDS:
        return jsonify({"error": "Unknown case or feature"}), 400
    state = load_state()
    try:
        state["answers"][answer_key(case_id, side, feature)] = normalize_answer(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    save_state(state)
    return jsonify({"ok": True, "csv_path": str(CSV_PATH)})


@app.get("/board/<case_id>/<side>/<feature>/<int:kernel>")
def board(case_id: str, side: str, feature: str, kernel: int):
    cases = case_lookup()
    case = cases.get((case_id, side))
    feature_spec = FEATURE_BY_ID.get(feature)
    if case is None or feature_spec is None:
        return ("Unknown case or feature", 404)
    try:
        kernel = normalize_kernel(kernel)
    except ValueError:
        return ("Invalid kernel", 400)
    path = board_path(case, feature_spec, kernel)
    if not path.exists():
        return (f"Board not found: {path}", 404)
    return send_file(path, mimetype="application/pdf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Structured qualitative evaluation helper for radiomic maps."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the default browser.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        Timer(0.8, lambda: webbrowser.open(url)).start()
    print(f"Qualitative evaluation app: {url}")
    print(f"Results CSV: {CSV_PATH}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
