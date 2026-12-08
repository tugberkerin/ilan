"""Generate skill-frequency and co-occurrence figures."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.normalizer import normalize_skills


def analyze(
    ground_truth_path: Path = Path("data/ornek/labeled_ground_truth.json"),
    output_dir: Path = Path("docs/figures"),
) -> dict[str, Any]:
    """Create compressed PNG charts and return their summary statistics."""
    records = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    frequency: Counter[str] = Counter()
    pairs: Counter[tuple[str, str]] = Counter()
    for record in records:
        skills = sorted(set(normalize_skills(record.get("true_technical_skills", []))))
        frequency.update(skills)
        pairs.update(itertools.combinations(skills, 2))

    output_dir.mkdir(parents=True, exist_ok=True)
    top_skills = frequency.most_common(15)
    frequency_frame = pd.DataFrame(top_skills, columns=["skill", "count"])
    frequency_frame = frequency_frame.iloc[::-1]
    plt.figure(figsize=(10, 7))
    plt.barh(
        frequency_frame["skill"],
        frequency_frame["count"],
        color="#2878b5",
    )
    plt.xlabel("İlan sayısı")
    plt.title("En sık talep edilen 15 teknik beceri")
    plt.tight_layout()
    plt.savefig(
        output_dir / "top_15_skills.png",
        dpi=200,
        pil_kwargs={"compress_level": 9},
    )
    plt.close()

    top_pairs = pairs.most_common(10)
    pair_skills = sorted({skill for pair, _ in top_pairs for skill in pair})
    matrix = [[0 for _ in pair_skills] for _ in pair_skills]
    index = {skill: i for i, skill in enumerate(pair_skills)}
    for (first, second), count in top_pairs:
        matrix[index[first]][index[second]] = count
        matrix[index[second]][index[first]] = count
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        matrix,
        xticklabels=pair_skills,
        yticklabels=pair_skills,
        annot=True,
        fmt="d",
        cmap="Blues",
    )
    plt.title("En sık birlikte geçen beceri çiftleri")
    plt.tight_layout()
    plt.savefig(
        output_dir / "top_10_cooccurrence.png",
        dpi=200,
        pil_kwargs={"compress_level": 9},
    )
    plt.close()
    return {"top_skills": top_skills, "top_pairs": top_pairs}


def main() -> int:
    """Run chart generation from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=Path("data/ornek/labeled_ground_truth.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    analyze(args.ground_truth, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
