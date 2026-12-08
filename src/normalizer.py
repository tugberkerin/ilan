"""Canonicalise skill names before comparison or evaluation."""

from __future__ import annotations

import re
import unicodedata

_ALIASES: dict[str, str] = {
    "reactjs": "react",
    "react.js": "react",
    "node.js": "nodejs",
    "node js": "nodejs",
    "postgres": "postgresql",
    "postgres db": "postgresql",
    "k8s": "kubernetes",
    "golang": "go",
    "py": "python",
    "python3": "python",
    "js": "javascript",
    "ts": "typescript",
    "tf": "terraform",
    "aws cloud": "aws",
    "google cloud platform": "gcp",
    "microsoft azure": "azure",
    "mongo db": "mongodb",
    "ms sql": "sql server",
    "c sharp": "c#",
    "nextjs": "next.js",
    "next js": "next.js",
    "tailwindcss": "tailwind css",
    "apache spark": "spark",
    "gcp google cloud platform": "gcp",
    "ci cd": "ci/cd",
    "cicd": "ci/cd",
    "ci cd pipelines": "ci/cd",
    "microsoft intune": "intune",
    "cisco meraki": "meraki",
    "microsoft 365": "microsoft 365",
    "azure ad": "azure ad",
    "active directory": "active directory",
    "aws cloudfront": "cloudfront",
    "aws api gateway": "api gateway",
    "ecs fargate": "fargate",
    "google cloud": "gcp",
}


def _clean_skill(skill: str) -> str:
    """Apply case, Unicode, punctuation, and whitespace normalisation."""
    normalized = unicodedata.normalize("NFKC", skill).strip().lower()
    normalized = re.sub(r"[\u2010-\u2015]", "-", normalized)
    normalized = re.sub(r"[^\w+#./\- ]", " ", normalized, flags=re.UNICODE)
    return re.sub(r"\s+", " ", normalized).strip()


def normalize_skills(skills: list[str]) -> list[str]:
    """Return unique, ordered, canonical skill names.

    Args:
        skills: Raw skill names from a rule-based extractor, LLM, or annotator.

    Returns:
        Lowercase canonical names with aliases resolved and duplicates removed.
    """
    normalized_skills: list[str] = []
    seen: set[str] = set()
    for skill in skills:
        if not isinstance(skill, str):
            continue
        cleaned = _clean_skill(skill)
        canonical = _ALIASES.get(cleaned, cleaned)
        if canonical and canonical not in seen:
            normalized_skills.append(canonical)
            seen.add(canonical)
    return normalized_skills
