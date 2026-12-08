"""Build a reproducible, scope-balanced manual-review benchmark."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from src.prepare_ground_truth import is_probably_english

TECH_TITLE_RE = re.compile(
    r"software|developer|engineer|data|devops|cloud|frontend|backend|"
    r"full[- ]stack|qa|quality assurance|automation|sre|site reliability|"
    r"machine learning|\bai\b|cyber|security engineer|database|platform|"
    r"mobile|web developer|systems engineer|network engineer|technical support",
    re.I,
)
TECH_TEXT_RE = re.compile(
    r"python|javascript|typescript|java|sql|react|angular|node\.js|docker|"
    r"kubernetes|terraform|aws|azure|gcp|postgresql|mongodb|api|graphql|"
    r"linux|git|github|jenkins|kafka|pytorch|tensorflow|salesforce|sap",
    re.I,
)
NONTECH_TITLE_RE = re.compile(
    r"customer service|patient care|copywriter|content writer|content creator|"
    r"marketing|sales|account executive|account manager|office assistant|"
    r"executive assistant|recruiter|human resources|\bhr\b|finance|legal|"
    r"operations|administrative|teacher|translator|social media",
    re.I,
)


def _score(record: dict[str, Any], pattern: re.Pattern[str]) -> int:
    """Count scope signals in title and description."""
    title = str(record.get("title", ""))
    description = str(record.get("description", ""))
    return 3 * bool(pattern.search(title)) + bool(pattern.search(description))


def _job_id(record: dict[str, Any]) -> str:
    """Return a stable identifier for Remotive or Arbeitnow records."""
    return str(record.get("id") or record.get("slug") or record.get("url") or "")


def build_benchmark(
    input_path: Path = Path("data/raw_jobs.json"),
    output_path: Path = Path("data/ornek/benchmark_100_review.json"),
    technical_count: int = 80,
    nontechnical_count: int = 20,
) -> list[dict[str, Any]]:
    """Select English jobs by role scope, independent of Ground Truth labels."""
    records = json.loads(input_path.read_text(encoding="utf-8"))
    english = [record for record in records if is_probably_english(record)]
    technical = [
        record for record in english
        if TECH_TITLE_RE.search(str(record.get("title", "")))
        or TECH_TEXT_RE.search(str(record.get("description", "")))
    ]
    nontechnical = [
        record for record in english
        if NONTECH_TITLE_RE.search(str(record.get("title", "")))
        and not TECH_TITLE_RE.search(str(record.get("title", "")))
    ]
    technical.sort(key=lambda item: (_score(item, TECH_TITLE_RE), _job_id(item)), reverse=True)
    nontechnical.sort(key=lambda item: (_score(item, NONTECH_TITLE_RE), _job_id(item)), reverse=True)
    selected = [(record, "software_technology") for record in technical[:technical_count]]
    selected.extend(
        (record, "non_software")
        for record in nontechnical[:nontechnical_count]
    )
    if len(selected) != technical_count + nontechnical_count:
        raise ValueError(
            f"Could not select {technical_count}+{nontechnical_count} jobs: "
            f"technical={len(technical)}, non_software={len(nontechnical)}"
        )
    result = [
        {
            "job_id": _job_id(record),
            "title": str(record.get("title", "")),
            "description": str(record.get("description", "")),
            "scope": scope,
            "true_technical_skills": [],
        }
        for record, scope in selected
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Benchmark oluşturuldu: {technical_count} teknik, "
        f"{nontechnical_count} teknik olmayan ilan."
    )
    return result


def main() -> int:
    """Build the benchmark from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw_jobs.json"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/ornek/benchmark_100_review.json"),
    )
    args = parser.parse_args()
    build_benchmark(args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
