"""Create an LLM-assisted draft for human Ground Truth annotation."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from html import unescape
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.baseline_extractor import extract_baseline_skills

if TYPE_CHECKING:
    from src.llm_extractor import LLMExtractor

LOGGER = logging.getLogger(__name__)
_ENGLISH_MARKERS = (
    " the ", " and ", " you ", " your ", " experience ", " skills ",
    " required ", " responsibilities ", " about ", " working ",
)
_NON_ENGLISH_MARKERS = (
    " der ", " die ", " das ", " und ", " für ", " mit ", " des ",
    " la ", " les ", " et ", " avec ", " le ", " de ",
)


def is_probably_english(record: dict[str, Any]) -> bool:
    """Apply a conservative, dependency-free language filter to a job record."""
    text = unescape(f"{record.get('title', '')} {record.get('description', '')}")
    text = re.sub(r"<[^>]+>", " ", text).lower()
    cleaned = re.sub(r"\s+", " ", text)
    padded = f" {cleaned} "
    english_score = sum(marker in padded for marker in _ENGLISH_MARKERS)
    non_english_score = sum(marker in padded for marker in _NON_ENGLISH_MARKERS)
    return english_score >= 2 and english_score > non_english_score * 2


def prepare_draft(
    input_path: Path = Path("data/ornek/sample_jobs.json"),
    output_path: Path = Path("data/ornek/draft_ground_truth.json"),
    limit: int = 60,
    extractor: LLMExtractor | None = None,
    request_pause_seconds: float = 2.0,
    use_baseline_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Generate an editable LLM draft for the first English sample jobs."""
    records = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Sample file must contain a JSON list")
    selected_records = [
        record for record in records
        if isinstance(record, dict) and is_probably_english(record)
    ][:limit]
    if len(selected_records) < limit:
        raise ValueError(
            f"Only {len(selected_records)} English jobs found; {limit} required."
        )
    if extractor is None:
        from src.llm_extractor import LLMExtractor

        extractor = LLMExtractor()
    draft: list[dict[str, Any]] = []
    for index, record in enumerate(selected_records):
        description = str(record.get("description", ""))
        try:
            extracted = extractor.extract(description)
            skills = extracted.technical_skills
        except Exception as exc:
            LOGGER.warning("Could not process job %s: %s", record.get("job_id"), exc)
            skills = []
        if use_baseline_fallback and not skills:
            skills = extract_baseline_skills(description)
        draft.append(
            {
                "job_id": str(record.get("job_id", "")),
                "title": str(record.get("title", "")),
                "description": description,
                "description_snippet": description[:500],
                "true_technical_skills": skills,
            }
        )
        if index < len(selected_records) - 1:
            time.sleep(request_pause_seconds)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return draft


def complete_existing_draft(
    draft_path: Path = Path("data/ornek/draft_ground_truth.json"),
    sample_path: Path = Path("data/ornek/sample_jobs.json"),
) -> list[dict[str, Any]]:
    """Fill empty draft labels locally without making additional API calls."""
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    descriptions = {
        str(record.get("job_id", "")): str(record.get("description", ""))
        for record in sample
        if isinstance(record, dict)
    }
    for record in draft:
        if not record.get("true_technical_skills"):
            description = descriptions.get(str(record.get("job_id", "")), "")
            record["true_technical_skills"] = extract_baseline_skills(description)
    draft_path.write_text(
        json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return draft


def create_manual_review_file(
    input_path: Path = Path("data/ornek/sample_jobs.json"),
    previous_draft_path: Path = Path("data/ornek/draft_ground_truth.json"),
    output_path: Path = Path("data/ornek/ground_truth_review.json"),
    limit: int = 60,
) -> list[dict[str, Any]]:
    """Write 60 English jobs with complete text for manual skill annotation."""
    records = json.loads(input_path.read_text(encoding="utf-8"))
    previous: dict[str, list[str]] = {}
    if previous_draft_path.exists():
        old_records = json.loads(previous_draft_path.read_text(encoding="utf-8"))
        previous = {
            str(record.get("job_id", "")): record.get("true_technical_skills", [])
            for record in old_records
            if isinstance(record, dict)
        }
    selected = [
        record for record in records
        if isinstance(record, dict) and is_probably_english(record)
    ][:limit]
    if len(selected) < limit:
        raise ValueError(f"Only {len(selected)} English jobs found; {limit} required.")
    review = [
        {
            "job_id": str(record.get("job_id", "")),
            "title": str(record.get("title", "")),
            "description": str(record.get("description", "")),
            "true_technical_skills": previous.get(str(record.get("job_id", "")), []),
        }
        for record in selected
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return review


def main() -> int:
    """Run Ground Truth draft preparation from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("data/ornek/sample_jobs.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/ornek/draft_ground_truth.json")
    )
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--complete-existing", action="store_true")
    parser.add_argument("--manual-review", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.manual_review:
        create_manual_review_file(args.input, output_path=args.output, limit=args.limit)
    elif args.complete_existing:
        complete_existing_draft(args.output, args.input)
    else:
        prepare_draft(args.input, args.output, args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
