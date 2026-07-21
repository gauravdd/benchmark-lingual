from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AlignedQuestion:
    row_id: int
    original_thai: str
    original_english: str


def _extract_questions(payload: dict[str, Any]) -> list[str]:
    questions: list[str] = []
    for article in payload.get("data", []):
        for paragraph in article.get("paragraphs", []):
            for qa in paragraph.get("qas", []):
                question = qa.get("question")
                if isinstance(question, str):
                    questions.append(question)
    return questions


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data: dict[str, Any] = json.load(file)
    return data


def load_aligned_questions(thai_path: Path, english_path: Path) -> list[AlignedQuestion]:
    thai_payload = _read_json(thai_path)
    english_payload = _read_json(english_path)

    thai_questions = _extract_questions(thai_payload)
    english_questions = _extract_questions(english_payload)

    if len(thai_questions) != len(english_questions):
        raise ValueError(
            "Mismatched question counts: "
            f"thai={len(thai_questions)} english={len(english_questions)}"
        )

    aligned: list[AlignedQuestion] = []
    for row_id, (original_thai, original_english) in enumerate(
        zip(thai_questions, english_questions)
    ):
        aligned.append(
            AlignedQuestion(
                row_id=row_id,
                original_thai=original_thai,
                original_english=original_english,
            )
        )

    return aligned
