from __future__ import annotations

import argparse
import csv
import json
import random
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_loader import AlignedQuestion, load_aligned_questions

SCHEMA_COLUMNS = [
    "row_id",
    "original_thai",
    "original_english",
    "llm_translated_english",
    "meaning_fidelity",
    "naturalness",
    "overall_score",
    "severity",
    "notes",
]

SEVERITY_BY_FIDELITY = {
    5: "none",
    4: "minor",
    3: "minor",
    2: "major",
    1: "critical",
}


@dataclass(frozen=True)
class RuntimeConfig:
    gemini_model: str
    judge_model: str
    gemini_api_key: str | None
    thai_path: Path
    english_path: Path
    output_csv: Path
    lingual_prompt_path: Path
    judge_prompt_path: Path
    start_index: int
    request_delay_seconds: float
    max_retries: int
    sample: int | None
    mock: bool


def _log(message: str) -> None:
    print(f"[run_eval] {message}", file=sys.stderr)


def _generate_gemini_text(
    *,
    model: str,
    api_key: str,
    prompt: str,
    system_instruction: str,
    response_mime_type: str,
    max_attempts: int,
) -> str:
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(api_key)}"
    )
    payload = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": response_mime_type,
        },
    }
    for attempt in range(1, max_attempts + 1):
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                response_data = json.loads(response.read().decode("utf-8"))
            return _extract_gemini_text(response_data)
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            transient = error.code in {429, 500, 502, 503, 504}
            if not transient or attempt == max_attempts:
                raise RuntimeError(f"Gemini HTTP error {error.code}: {body}") from error
            retry_after_header = error.headers.get("Retry-After") if error.headers else None
            retry_after_seconds: float | None = None
            if retry_after_header:
                try:
                    retry_after_seconds = float(retry_after_header)
                except ValueError:
                    retry_after_seconds = None

            backoff_delay = float(2 ** (attempt - 1))
            jitter = random.uniform(0.0, 0.5)
            delay = max(retry_after_seconds or 0.0, backoff_delay) + jitter
            print(
                f"Transient Gemini HTTP error {error.code}. Retrying in {delay}s "
                f"(attempt {attempt}/{max_attempts})",
                file=sys.stderr,
            )
            time.sleep(delay)
        except urllib.error.URLError as error:
            if attempt == max_attempts:
                raise RuntimeError(f"Gemini connection error: {error}") from error
            backoff_delay = float(2 ** (attempt - 1))
            jitter = random.uniform(0.0, 0.5)
            delay = backoff_delay + jitter
            print(
                f"Transient Gemini connection error. Retrying in {delay}s "
                f"(attempt {attempt}/{max_attempts})",
                file=sys.stderr,
            )
            time.sleep(delay)

    raise RuntimeError("Gemini call failed after retries")


def _extract_gemini_text(response_data: dict[str, Any]) -> str:
    candidates = response_data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise RuntimeError(f"Gemini response missing candidates: {response_data}")

    first_candidate = candidates[0]
    content = first_candidate.get("content", {})
    parts = content.get("parts", [])
    if not isinstance(parts, list) or not parts:
        raise RuntimeError(f"Gemini response missing content parts: {response_data}")

    text = parts[0].get("text")
    if not isinstance(text, str):
        raise RuntimeError(f"Gemini response text not found: {response_data}")
    return text.strip()


def _load_runtime_config(args: argparse.Namespace) -> RuntimeConfig:
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
    judge_model = os.getenv("JUDGE_MODEL", gemini_model)
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    return RuntimeConfig(
        gemini_model=gemini_model,
        judge_model=judge_model,
        gemini_api_key=gemini_api_key,
        thai_path=Path(args.thai_path),
        english_path=Path(args.english_path),
        output_csv=Path(args.output_csv),
        lingual_prompt_path=Path(args.lingual_prompt_path),
        judge_prompt_path=Path(args.judge_prompt_path),
        start_index=args.start_index,
        request_delay_seconds=args.request_delay,
        max_retries=args.max_retries,
        sample=args.sample,
        mock=args.mock,
    )


def _load_prompt_text(path: Path) -> str:
    if not path.exists():
        raise ValueError(f"Prompt file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Prompt file is empty: {path}")
    return text


def _judge_user_prompt(original_english: str, candidate_english: str) -> str:
    return (
        "Score the candidate translation against gold reference.\n"
        f"gold_reference: {original_english}\n"
        f"candidate_translation: {candidate_english}\n"
        "Return JSON fields: meaning_fidelity, naturalness, overall_score, severity, notes"
    )


def _translate_row(config: RuntimeConfig, system_prompt: str, original_thai: str) -> str:
    if config.mock:
        return f"[MOCK TRANSLATION] {original_thai.strip()}"

    if not config.gemini_api_key:
        raise ValueError("Missing API key. Set GEMINI_API_KEY in .env or environment.")

    return _generate_gemini_text(
        model=config.gemini_model,
        api_key=config.gemini_api_key,
        prompt=original_thai,
        system_instruction=system_prompt,
        response_mime_type="text/plain",
        max_attempts=config.max_retries,
    )


def _extract_json_block(raw_text: str) -> str:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        stripped = stripped.replace("json", "", 1).strip()

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Judge output did not contain JSON object: {raw_text}")
    return stripped[start : end + 1]


def _score_row(config: RuntimeConfig, system_prompt: str, gold: str, candidate: str) -> dict[str, Any]:
    if config.mock:
        return {
            "notes": "Mock scoring path for pipeline validation only.",
            "meaning_fidelity": 3,
            "naturalness": 3,
            "overall_score": 3,
            "severity": "minor",
        }

    if not config.gemini_api_key:
        raise ValueError("Missing API key. Set GEMINI_API_KEY in .env or environment.")

    raw = _generate_gemini_text(
        model=config.judge_model,
        api_key=config.gemini_api_key,
        prompt=_judge_user_prompt(gold, candidate),
        system_instruction=system_prompt,
        response_mime_type="application/json",
        max_attempts=config.max_retries,
    )
    json_payload = _extract_json_block(raw)
    parsed: dict[str, Any] = json.loads(json_payload)
    return parsed


def _normalize_scores(judge_payload: dict[str, Any]) -> tuple[int, int, int, str, str]:
    try:
        meaning_fidelity = int(judge_payload["meaning_fidelity"])
        naturalness = int(judge_payload["naturalness"])
    except KeyError as error:
        raise ValueError(f"Judge output missing required key: {error}") from error
    except (TypeError, ValueError) as error:
        raise ValueError(f"Judge output contains non-integer scores: {judge_payload}") from error

    if meaning_fidelity not in SEVERITY_BY_FIDELITY:
        raise ValueError(f"meaning_fidelity must be 1-5: {meaning_fidelity}")
    if naturalness < 1 or naturalness > 5:
        raise ValueError(f"naturalness must be 1-5: {naturalness}")

    notes = str(judge_payload.get("notes", "")).strip()
    if not notes:
        raise ValueError("Judge output must include non-empty notes")

    overall_score = min(meaning_fidelity, naturalness)
    severity = SEVERITY_BY_FIDELITY[meaning_fidelity]
    return meaning_fidelity, naturalness, overall_score, severity, notes


def _rows_for_run(rows: list[AlignedQuestion], sample: int | None, start_index: int) -> list[AlignedQuestion]:
    if start_index < 0:
        raise ValueError("--start-index must be >= 0")
    if start_index >= len(rows):
        raise ValueError(
            f"--start-index {start_index} is out of range for dataset size {len(rows)}"
        )

    sliced_rows = rows[start_index:]

    if sample is None:
        return sliced_rows
    if sample <= 0:
        raise ValueError("--sample must be a positive integer")
    return sliced_rows[:sample]


def _validate_written_csv(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"Temporary output is empty: {path}")

    with path.open("r", encoding="utf-8", newline="") as in_file:
        reader = csv.DictReader(in_file)
        if reader.fieldnames != SCHEMA_COLUMNS:
            raise RuntimeError(
                "Temporary output has invalid CSV header: "
                f"expected {SCHEMA_COLUMNS}, got {reader.fieldnames}"
            )


def run(config: RuntimeConfig) -> int:
    start_time = time.time()
    _log("Starting evaluation run")
    _log(
        "mode="
        + ("mock" if config.mock else "live")
        + f", translate_model={config.gemini_model}, judge_model={config.judge_model}"
    )
    _log(f"datasets: thai={config.thai_path}, english={config.english_path}")
    _log(f"prompts: lingual={config.lingual_prompt_path}, judge={config.judge_prompt_path}")

    rows = load_aligned_questions(config.thai_path, config.english_path)
    _log(f"Loaded {len(rows)} aligned rows")

    run_rows = _rows_for_run(rows, config.sample, config.start_index)
    if run_rows:
        _log(
            f"Selected {len(run_rows)} row(s), row_id range {run_rows[0].row_id}..{run_rows[-1].row_id}"
        )

    lingual_system_prompt = _load_prompt_text(config.lingual_prompt_path)
    judge_system_prompt = _load_prompt_text(config.judge_prompt_path)
    _log("Loaded prompt files")

    config.output_csv.parent.mkdir(parents=True, exist_ok=True)
    temp_output_csv = config.output_csv.with_suffix(config.output_csv.suffix + ".tmp")
    _log(f"Writing output to temporary file {temp_output_csv}")
    with temp_output_csv.open("w", encoding="utf-8", newline="") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=SCHEMA_COLUMNS)
        writer.writeheader()
        _log("CSV header written")

        for idx, row in enumerate(run_rows, start=1):
            try:
                _log(f"row_id={row.row_id}: translating")
                translated = _translate_row(config, lingual_system_prompt, row.original_thai)
                if not config.mock and config.request_delay_seconds > 0:
                    time.sleep(config.request_delay_seconds)
                _log(f"row_id={row.row_id}: scoring")
                judge_payload = _score_row(
                    config,
                    system_prompt=judge_system_prompt,
                    gold=row.original_english,
                    candidate=translated,
                )
                if not config.mock and config.request_delay_seconds > 0:
                    time.sleep(config.request_delay_seconds)
                meaning_fidelity, naturalness, overall_score, severity, notes = _normalize_scores(
                    judge_payload
                )

                writer.writerow(
                    {
                        "row_id": row.row_id,
                        "original_thai": row.original_thai,
                        "original_english": row.original_english,
                        "llm_translated_english": translated,
                        "meaning_fidelity": meaning_fidelity,
                        "naturalness": naturalness,
                        "overall_score": overall_score,
                        "severity": severity,
                        "notes": notes,
                    }
                )
                _log(
                    f"row_id={row.row_id}: wrote result "
                    f"(mf={meaning_fidelity}, nat={naturalness}, overall={overall_score}, sev={severity})"
                )
            except Exception as error:
                raise RuntimeError(f"row_id={row.row_id} failed: {error}") from error

            if idx % 25 == 0 or idx == len(run_rows):
                _log(f"Progress {idx}/{len(run_rows)}")

    _validate_written_csv(temp_output_csv)
    temp_output_csv.replace(config.output_csv)
    _log(f"Replaced {config.output_csv} with completed output")

    elapsed = time.time() - start_time
    _log(f"Completed in {elapsed:.2f}s")
    print(f"Wrote results: {config.output_csv}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Thai to English translation fidelity eval")
    parser.add_argument(
        "--thai-path",
        default="datasets/xquad.th.json",
        help="Path to xquad.th.json",
    )
    parser.add_argument(
        "--english-path",
        default="datasets/xquad.en.json",
        help="Path to xquad.en.json",
    )
    parser.add_argument(
        "--output-csv",
        default="results/results.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--lingual-prompt-path",
        default="prompts/lingual_prompt.md",
        help="Path to translation system prompt",
    )
    parser.add_argument(
        "--judge-prompt-path",
        default="prompts/judge_prompt.md",
        help="Path to scoring system prompt",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start processing from this row index to resume interrupted runs",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.5,
        help="Delay in seconds between live API calls to reduce rate-limit errors",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=7,
        help="Max retry attempts for transient API errors",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Optional sample size for quick runs",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run without API calls using mock clients for pipeline validation",
    )
    return parser.parse_args()


def _load_dotenv_file(path: Path = Path(".env")) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value

    _log(f"Loaded environment from {path}")


def main() -> int:
    _load_dotenv_file()
    args = parse_args()
    config = _load_runtime_config(args)
    try:
        return run(config)
    except (ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
