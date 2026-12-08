"""Command-line orchestration for the complete research workflow."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.analyzer import analyze
from src.collector import CollectorConfig, JobCollector
from src.evaluator import evaluate
from src.prepare_ground_truth import prepare_draft


def main() -> int:
    """Execute one or more explicitly selected workflow stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--collect", action="store_true")
    group.add_argument("--prepare-gt", action="store_true")
    group.add_argument("--evaluate", action="store_true")
    group.add_argument("--analyze", action="store_true")
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.collect or args.all:
        JobCollector(CollectorConfig()).collect()
    if args.prepare_gt or args.all:
        prepare_draft()
    labeled_path = Path("data/ornek/labeled_ground_truth.json")
    if (args.evaluate or args.all) and not labeled_path.exists():
        if args.evaluate:
            raise FileNotFoundError(
                "labeled_ground_truth.json is required; review the draft first."
            )
        print("Draft hazırlandı. Değerlendirme için insan doğrulaması bekleniyor.")
        return 0
    if args.evaluate or args.all:
        evaluate()
    if args.analyze or args.all:
        analyze()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
