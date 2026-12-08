"""Dictionary and regular-expression baseline for technical skills."""

from __future__ import annotations

import re

from src.normalizer import normalize_skills

# Canonical name -> one or more expressions.  Expressions are deliberately
# explicit for ambiguous short tokens such as Java and Go.
TECHNICAL_SKILL_PATTERNS: dict[str, tuple[str, ...]] = {
    "python": (r"python(?:\s*3(?:\.\d+)?)?",),
    "java": (r"java(?!script)",),
    "javascript": (r"javascript|java\s*script",),
    "typescript": (r"typescript|type\s*script",),
    "c++": (r"c\+\+",),
    "c#": (r"c\s*#|csharp",),
    "go": (r"golang|go\s+language",),
    "rust": (r"rust",),
    "php": (r"php",),
    "ruby": (r"ruby",),
    "scala": (r"scala",),
    "kotlin": (r"kotlin",),
    "swift": (r"swift",),
    "react": (r"react(?:\.js|js)?",),
    "next.js": (r"next(?:\.js|js)",),
    "angular": (r"angular(?:\.js)?",),
    "vue": (r"vue(?:\.js)?",),
    "tailwind css": (r"tailwind\s*css|tailwindcss",),
    "nodejs": (r"node(?:\.js|\s+js)?",),
    "express": (r"express(?:\.js)?",),
    "django": (r"django",),
    "flask": (r"flask",),
    "spring": (r"spring(?:\s+boot)?",),
    "dotnet": (r"\.net|dotnet",),
    "sql": (r"sql",),
    "postgresql": (r"postgres(?:ql)?",),
    "mysql": (r"mysql",),
    "mongodb": (r"mongo(?:db)?",),
    "redis": (r"redis",),
    "elasticsearch": (r"elastic(?:search)?",),
    "aws": (r"aws|amazon web services",),
    "azure": (r"azure|microsoft azure",),
    "gcp": (r"gcp|google cloud(?: platform)?",),
    "docker": (r"docker",),
    "kubernetes": (r"kubernetes|k8s",),
    "terraform": (r"terraform",),
    "ansible": (r"ansible",),
    "jenkins": (r"jenkins",),
    "github actions": (r"github\s+actions",),
    "git": (r"git(?!hub|lab)",),
    "linux": (r"linux",),
    "graphql": (r"graphql",),
    "rest api": (r"rest(?:ful)?\s+api",),
    "kafka": (r"kafka",),
    "spark": (r"apache\s+spark|spark",),
    "databricks": (r"databricks",),
    "dbt": (r"\bdbt\b",),
    "mlflow": (r"mlflow",),
    "kubeflow": (r"kubeflow",),
    "apache airflow": (r"apache\s+airflow|airflow",),
    "intune": (r"intune",),
    "meraki": (r"meraki",),
    "microsoft 365": (r"microsoft\s+365|office\s+365",),
    "active directory": (r"active\s+directory",),
    "azure ad": (r"azure\s+ad|azure active directory",),
    "cloudfront": (r"cloudfront",),
    "api gateway": (r"api\s+gateway",),
    "fargate": (r"fargate",),
    "pandas": (r"pandas",),
    "numpy": (r"numpy",),
    "pytorch": (r"pytorch",),
    "tensorflow": (r"tensorflow",),
}


def extract_baseline_skills(text: str) -> list[str]:
    """Extract canonical technical skills using compiled regex patterns.

    Bare ``go`` is intentionally excluded because it is a common English verb;
    the baseline accepts ``golang`` or the phrase ``go language`` instead.
    ``java`` also has a negative lookahead so it cannot match JavaScript.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    found: list[str] = []
    for canonical, patterns in TECHNICAL_SKILL_PATTERNS.items():
        matched = any(
            re.search(rf"(?<!\w)(?:{pattern})(?!\w)", text, re.I)
            for pattern in patterns
        )
        if matched:
            found.append(canonical)
    return normalize_skills(found)
