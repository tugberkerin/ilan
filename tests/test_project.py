"""Deterministic unit tests for the extraction and evaluation pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from src.baseline_extractor import extract_baseline_skills
from src.collector import CollectorConfig, JobCollector
from src.evaluator import evaluate_method
from src.llm_extractor import LLMExtractor
from src.normalizer import normalize_skills
from src.prepare_ground_truth import prepare_draft


def test_baseline_regex_boundaries() -> None:
    """Java must not match JavaScript, and C# must remain distinguishable."""
    skills = extract_baseline_skills("JavaScript and C# are required; Java is not.")
    assert "javascript" in skills
    assert "c#" in skills
    assert "java" in skills
    assert "c++" not in skills
    assert extract_baseline_skills("We go to the office and go home.") == []


def test_skill_normalization() -> None:
    """Common spelling variants must resolve to canonical names."""
    assert normalize_skills(["React.js", "NodeJS", "POSTGRES", "react"]) == [
        "react",
        "nodejs",
        "postgresql",
    ]


def test_llm_schema_validation_and_retry(monkeypatch: Any) -> None:
    """A malformed first response must be retried and then Pydantic-validated."""
    responses = [
        {"choices": [{"message": {"content": "not-json"}}]},
        {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "technical_skills": ["React.js"],
                                "soft_skills": ["teamwork"],
                                "experience_years": 3,
                            }
                        )
                    }
                }
            ],
            "usage": {"total_tokens": 12},
        },
    ]
    calls = {"count": 0}

    class FakeResponse:
        ok = True
        status_code = 200
        text = ""

        def __init__(self, payload: dict[str, Any]) -> None:
            self.payload = payload

        def json(self) -> dict[str, Any]:
            return self.payload

    def fake_post(*args: Any, **kwargs: Any) -> FakeResponse:
        del args, kwargs
        payload = responses[calls["count"]]
        calls["count"] += 1
        return FakeResponse(payload)

    monkeypatch.setitem(sys.modules, "groq", None)
    monkeypatch.setattr("requests.post", fake_post)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    result = LLMExtractor(
        provider="groq", max_retries=1, backoff_seconds=0
    ).extract("React.js developer")

    assert calls["count"] == 2
    assert result.technical_skills == ["react"]
    assert result.experience_years == 3


def test_evaluator_metrics() -> None:
    """Known TP/FP/FN counts must produce mathematically correct metrics."""
    records = [
        {
            "job_id": "1",
            "description_snippet": "irrelevant",
            "true_technical_skills": ["python", "sql"],
        }
    ]
    result = evaluate_method(records, lambda _: ["python", "java"])
    assert result["micro"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert result["error_analysis"][0]["false_positives"] == ["java"]
    assert result["error_analysis"][0]["false_negatives"] == ["sql"]


def test_collector_anonymization(tmp_path: Path) -> None:
    """Email and phone identifiers must not reach persisted outputs."""

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "jobs": [
                    {
                        "id": "job-1",
                        "title": "Python Engineer",
                        "description": "Contact a@example.com at +90 555 123 4567.",
                    }
                ]
            }

    class FakeSession:
        def __init__(self) -> None:
            self.headers: dict[str, str] = {}

        def get(self, *args: Any, **kwargs: Any) -> FakeResponse:
            del args, kwargs
            return FakeResponse()

    config = CollectorConfig(
        min_jobs=1,
        rate_limit_seconds=0,
        raw_output=tmp_path / "raw.json",
        sample_output=tmp_path / "sample.json",
        categories=("software-dev",),
    )
    JobCollector(config, FakeSession()).collect()
    raw_text = (tmp_path / "raw.json").read_text(encoding="utf-8")
    assert "a@example.com" not in raw_text
    assert "+90 555 123 4567" not in raw_text
    assert "[CONTACT_REMOVED]" in raw_text


def test_prepare_draft_schema(tmp_path: Path) -> None:
    """The human-review draft must contain all required annotation fields."""

    class FakeExtractor:
        def extract(self, text: str) -> Any:
            assert text
            return type("Result", (), {"technical_skills": ["Python"]})()

    source = tmp_path / "sample.json"
    target = tmp_path / "draft.json"
    source.write_text(
        json.dumps(
            [
                {
                    "job_id": "1",
                    "title": "Engineer",
                    "description": "We need a Python engineer with experience and skills.",
                }
            ]
        ),
        encoding="utf-8",
    )
    prepare_draft(source, target, limit=1, extractor=FakeExtractor(), request_pause_seconds=0)
    result = json.loads(target.read_text(encoding="utf-8"))
    assert result == [
        {
            "job_id": "1",
            "title": "Engineer",
            "description": "We need a Python engineer with experience and skills.",
            "description_snippet": "We need a Python engineer with experience and skills.",
            "true_technical_skills": ["Python"],
        }
    ]
