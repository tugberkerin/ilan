"""Create a technical-only view without modifying the original Ground Truth."""

from __future__ import annotations

import argparse
import json
import re
from html import unescape
from pathlib import Path
from typing import Any

from src.normalizer import normalize_skills

ALLOWED_TECH_SKILLS = {
    "python", "javascript", "typescript", "java", "c", "c++", "c#", "go",
    "rust", "ruby", "php", "swift", "kotlin", "scala", "sql", "html", "css",
    "react", "next.js", "vue", "angular", "svelte", "nuxt.js", "nodejs",
    "express", "nestjs", "django", "fastapi", "flask", "rails", "spring",
    "laravel", "symfony", "dotnet", "asp.net", "react native", "flutter",
    "electron", "jetpack compose", "tailwind css", "postgresql", "mysql",
    "mongodb", "redis", "elasticsearch", "snowflake", "dynamodb", "rds",
    "sqlite", "firebase", "convex", "aws", "gcp", "azure", "aws lambda",
    "ecs", "fargate", "s3", "cloudfront", "cognito", "aws bedrock",
    "cloud run", "docker", "kubernetes", "terraform", "github actions", "gitlab",
    "github", "git", "ci/cd", "jenkins", "apache airflow", "apache kafka",
    "spark", "databricks", "dbt", "mlflow", "kubeflow", "opentelemetry",
    "datadog", "sentry", "grafana", "prometheus", "langchain",
    "llamaindex", "pydantic", "openai sdk", "huggingface", "ros 2", "ros",
    "rest api", "graphql", "grpc", "websockets", "protocol buffers", "figma",
    "jira", "confluence", "n8n", "linux", "bash", "hl7", "fhir", "intune",
    "meraki", "microsoft 365", "active directory", "azure ad", "cloudfront",
    "api gateway", "fargate",
    "sap s/4hana", "sap btp", "salesforce", "hubspot", "ethereum", "solidity",
}

ALIASES = {
    "react.js": "react",
    "reactjs": "react",
    "vue.js": "vue",
    "vuejs": "vue",
    "node.js": "nodejs",
    "golang": "go",
    "restful apis": "rest api",
    "rest apis": "rest api",
    "ruby on rails": "rails",
    "postgres": "postgresql",
}


def _clean_description(value: Any) -> str:
    """Remove HTML and collapse whitespace in a job description."""
    text = unescape(str(value or ""))
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()


def clean_dataset(
    input_path: str | Path,
    output_path: str | Path,
    min_skills: int = 2,
) -> list[dict[str, Any]]:
    """Write a technical-only dataset while preserving the source dataset.

    This is a scope-selection utility, not a replacement for the complete
    benchmark.  Filtering by labels must be reported separately because it
    removes negative examples and can inflate apparent model performance.
    """
    data = json.loads(Path(input_path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Input dataset must contain a JSON list")
    cleaned: list[dict[str, Any]] = []
    for job in data:
        if not isinstance(job, dict):
            continue
        raw_skills = job.get("true_technical_skills", [])
        if isinstance(raw_skills, str):
            raw_skills = [raw_skills]
        normalized = normalize_skills(list(raw_skills))
        filtered = []
        for skill in normalized:
            canonical = ALIASES.get(skill, skill)
            if canonical in ALLOWED_TECH_SKILLS and canonical not in filtered:
                filtered.append(canonical)
        if len(filtered) < min_skills:
            continue
        cleaned.append(
            {
                "job_id": str(job.get("job_id", "")),
                "title": str(job.get("title", "")),
                "description": _clean_description(job.get("description", "")),
                "true_technical_skills": filtered,
            }
        )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{len(data)} ilandan {len(cleaned)} teknik ilan üretildi.")
    return cleaned


def main() -> int:
    """Run technical dataset cleaning from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/ornek/labeled_ground_truth.json"))
    parser.add_argument("--output", type=Path, default=Path("data/ornek/labeled_ground_truth_clean.json"))
    parser.add_argument("--min-skills", type=int, default=2)
    args = parser.parse_args()
    clean_dataset(args.input, args.output, args.min_skills)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
