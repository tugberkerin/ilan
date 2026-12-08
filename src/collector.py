"""Collect, anonymise, and persist technology job postings.

The collector uses Remotive's publicly documented remote-jobs endpoint.  It
queries several technology-related categories, de-duplicates postings by
their API identifier, and fails explicitly when the requested minimum cannot
be reached.  No API key is required for this endpoint.

Example:
    python -m src.collector --min-jobs 250
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from typing import Any, Iterable, Mapping

import requests

LOGGER = logging.getLogger(__name__)
API_URL = "https://remotive.com/api/remote-jobs"
ARBEITNOW_API_URL = "https://www.arbeitnow.com/api/job-board-api"
DEFAULT_CATEGORIES = (
    "software-dev",
    "data",
    "devops",
    "qa",
    "product",
    "customer-support",
)
ENGLISH_MARKERS = (
    " the ", " and ", " you ", " your ", " experience ", " skills ",
    " required ", " responsibilities ", " about ", " working ",
)
NON_ENGLISH_MARKERS = (
    " der ", " die ", " das ", " und ", " für ", " mit ", " des ",
    " la ", " les ", " et ", " avec ", " le ", " de ",
)

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)"
)
CONTACT_LABEL_RE = re.compile(
    r"(?im)\b(?:contact|iletişim|recruiter|hiring manager|hr|insan kaynakları)"
    r"\s*[:：-]?\s*[^\n.]{0,120}"
)
HTML_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class CollectorConfig:
    """Runtime settings for :class:`JobCollector`.

    Attributes:
        min_jobs: Minimum number of unique postings required for success.
        timeout_seconds: Per-request connection and read timeout.
        rate_limit_seconds: Delay between consecutive API requests.
        raw_output: Path for the complete anonymised collection.
        sample_output: Path for the first 100 records in the public schema.
        categories: Remotive categories queried in order.
    """

    min_jobs: int = 250
    timeout_seconds: float = 20.0
    rate_limit_seconds: float = 1.0
    raw_output: Path = Path("data/raw_jobs.json")
    sample_output: Path = Path("data/ornek/sample_jobs.json")
    categories: tuple[str, ...] = DEFAULT_CATEGORIES


class JobCollector:
    """Fetch and persist anonymised job postings from Remotive."""

    def __init__(
        self,
        config: CollectorConfig | None = None,
        session: requests.Session | None = None,
    ) -> None:
        """Initialise a collector with optional testable dependencies."""
        self.config = config or CollectorConfig()
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "job-skill-analysis/1.0"})

    def collect(self) -> list[dict[str, Any]]:
        """Collect at least the configured minimum number of unique jobs.

        Returns:
            A list of anonymised, complete API records.

        Raises:
            RuntimeError: If the API is reachable but yields too few jobs.
        """
        jobs_by_id: dict[str, dict[str, Any]] = {}
        for index, category in enumerate(self.config.categories):
            if index:
                time.sleep(self.config.rate_limit_seconds)
            try:
                response = self.session.get(
                    API_URL,
                    params={"category": category, "limit": 100},
                    timeout=self.config.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
            except (requests.RequestException, ValueError) as exc:
                LOGGER.warning("Category %s could not be collected: %s", category, exc)
                continue

            for raw_job in self._extract_jobs(payload):
                job_id = self._record_id(raw_job)
                if job_id and job_id not in jobs_by_id:
                    jobs_by_id[job_id] = self._anonymise_record(raw_job)

            LOGGER.info("Collected %d unique jobs after %s", len(jobs_by_id), category)
            if len(jobs_by_id) >= self.config.min_jobs:
                break

        if len(jobs_by_id) < self.config.min_jobs:
            self._collect_from_arbeitnow(jobs_by_id)

        jobs = list(jobs_by_id.values())
        if len(jobs) < self.config.min_jobs:
            raise RuntimeError(
                f"Only {len(jobs)} unique jobs collected; "
                f"at least {self.config.min_jobs} are required."
            )
        self._write_json(self.config.raw_output, jobs)
        english_jobs = [job for job in jobs if self._is_probably_english(job)]
        sample_source = english_jobs if len(english_jobs) >= 100 else jobs
        sample = [self._sample_job(job) for job in sample_source[:100]]
        self._write_json(self.config.sample_output, sample)
        return jobs

    @staticmethod
    def _is_probably_english(record: Mapping[str, Any]) -> bool:
        """Identify English postings without adding a language package."""
        text = " ".join(
            str(record.get(field, "")) for field in ("title", "description")
        ).lower()
        cleaned = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text))
        padded = f" {cleaned} "
        english = sum(marker in padded for marker in ENGLISH_MARKERS)
        other = sum(marker in padded for marker in NON_ENGLISH_MARKERS)
        return english >= 2 and english > other * 2

    def _collect_from_arbeitnow(
        self, jobs_by_id: dict[str, dict[str, Any]]
    ) -> None:
        """Use Arbeitnow as a public fallback when Remotive is insufficient."""
        try:
            response = self.session.get(
                ARBEITNOW_API_URL, timeout=self.config.timeout_seconds
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            LOGGER.warning("Arbeitnow fallback failed: %s", exc)
            return

        technology_terms = re.compile(
            r"software|developer|engineer|data|python|java|javascript|devops|"
            r"cloud|sql|cyber|web|frontend|backend|infrastructure|machine learning|"
            r"qa|test automation|technology|\bit\b",
            re.I,
        )
        for raw_job in self._extract_jobs(payload):
            searchable = " ".join(
                str(raw_job.get(field, ""))
                for field in ("title", "description", "tags")
            )
            job_id = self._record_id(raw_job)
            if technology_terms.search(searchable) and job_id not in jobs_by_id:
                jobs_by_id[job_id] = self._anonymise_record(raw_job)

    @staticmethod
    def _record_id(record: Mapping[str, Any]) -> str:
        """Return a stable identifier across supported API schemas."""
        return str(
            record.get("id") or record.get("slug") or record.get("url") or ""
        ).strip()

    @staticmethod
    def _extract_jobs(payload: Any) -> Iterable[Mapping[str, Any]]:
        """Yield dictionary-shaped job records from an API payload."""
        if not isinstance(payload, Mapping):
            return ()
        jobs = payload.get("jobs", payload.get("data", ()))
        if not isinstance(jobs, list):
            return ()
        return (job for job in jobs if isinstance(job, Mapping))

    @staticmethod
    def _anonymise_text(value: str) -> str:
        """Remove common direct identifiers from externally supplied text."""
        cleaned = unescape(HTML_RE.sub(" ", value))
        cleaned = EMAIL_RE.sub("[EMAIL_REMOVED]", cleaned)
        cleaned = PHONE_RE.sub("[PHONE_REMOVED]", cleaned)
        cleaned = CONTACT_LABEL_RE.sub("[CONTACT_REMOVED]", cleaned)
        return re.sub(r"\s+", " ", cleaned).strip()

    @classmethod
    def _anonymise_record(cls, record: Mapping[str, Any]) -> dict[str, Any]:
        """Recursively anonymise string values while retaining job metadata."""
        result: dict[str, Any] = {}
        for key, value in record.items():
            if isinstance(value, str):
                result[str(key)] = cls._anonymise_text(value)
            elif isinstance(value, list):
                result[str(key)] = [
                    cls._anonymise_text(item) if isinstance(item, str) else item
                    for item in value
                ]
            else:
                result[str(key)] = value
        return result

    @staticmethod
    def _sample_job(job: Mapping[str, Any]) -> dict[str, str]:
        """Convert a full API record to the repository sample schema."""
        return {
            "job_id": JobCollector._record_id(job),
            "title": str(job.get("title", "")),
            "description": str(job.get("description", "")),
        }

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        """Create parent directories and write UTF-8 JSON for CLI use."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the collector."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-jobs", type=int, default=250)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--rate-limit", type=float, default=1.0)
    return parser.parse_args()


def main() -> int:
    """Run collection from the command line and return a process status."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    if args.min_jobs <= 0 or args.timeout <= 0 or args.rate_limit < 0:
        raise ValueError(
            "min-jobs and timeout must be positive; rate-limit cannot be negative"
        )
    JobCollector(
        CollectorConfig(
            min_jobs=args.min_jobs,
            timeout_seconds=args.timeout,
            rate_limit_seconds=args.rate_limit,
        )
    ).collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
