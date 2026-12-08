"""Evaluate baseline and LLM skill extraction against Ground Truth."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from src.baseline_extractor import extract_baseline_skills
from src.normalizer import normalize_skills

if TYPE_CHECKING:
    from src.llm_extractor import LLMExtractor

SkillExtractor = Callable[[str], list[str]]


def _scores(true: set[str], predicted: set[str]) -> dict[str, float]:
    """Calculate precision, recall, and F1 for one job."""
    tp = len(true & predicted)
    fp = len(predicted - true)
    fn = len(true - predicted)
    precision = tp / (tp + fp) if tp + fp else float(not true)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_method(
    records: list[dict[str, Any]],
    extractor: SkillExtractor,
) -> dict[str, Any]:
    """Evaluate one extractor and return micro, macro, and error examples."""
    all_true: set[str] = set()
    all_predicted: set[str] = set()
    true_count = predicted_count = tp_count = 0
    per_job: list[dict[str, float]] = []
    errors: list[dict[str, Any]] = []
    for record in records:
        truth = set(normalize_skills(record.get("true_technical_skills", [])))
        description = record.get("description", record.get("description_snippet", ""))
        predicted = set(extractor(str(description)))
        all_true.update(truth)
        all_predicted.update(predicted)
        true_count += len(truth)
        predicted_count += len(predicted)
        tp_count += len(truth & predicted)
        per_job.append(_scores(truth, predicted))
        fp = sorted(predicted - truth)
        fn = sorted(truth - predicted)
        if fp or fn:
            errors.append(
                {
                    "job_id": record.get("job_id"),
                    "false_positives": fp,
                    "false_negatives": fn,
                }
            )
    micro_precision = tp_count / predicted_count if predicted_count else 0.0
    micro_recall = tp_count / true_count if true_count else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    macro = {
        key: sum(score[key] for score in per_job) / len(per_job)
        for key in ("precision", "recall", "f1")
    } if per_job else {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    return {
        "micro": {
            "precision": micro_precision,
            "recall": micro_recall,
            "f1": micro_f1,
        },
        "macro": macro,
        "error_analysis": errors[:5],
    }


def evaluate(
    ground_truth_path: Path = Path("data/ornek/labeled_ground_truth.json"),
    llm_extractor: LLMExtractor | None = None,
    request_pause_seconds: float = 5.0,
) -> dict[str, Any]:
    """Evaluate Regex and LLM methods using the labeled answer key."""
    records = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Ground Truth file must contain a JSON list")
    if llm_extractor is None:
        from src.llm_extractor import LLMExtractor

        llm_extractor = LLMExtractor()
    last_request = [0.0]

    def llm(text: str) -> list[str]:
        """Call the LLM at a free-tier-safe request rate."""
        elapsed = time.monotonic() - last_request[0]
        if last_request[0] and elapsed < request_pause_seconds:
            time.sleep(request_pause_seconds - elapsed)
        last_request[0] = time.monotonic()
        return llm_extractor.extract(text).technical_skills
    result = {
        "regex": evaluate_method(records, extract_baseline_skills),
        "llm": evaluate_method(records, llm),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> int:
    """Run evaluation from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=Path("data/ornek/labeled_ground_truth.json"),
    )
    parser.add_argument("--request-pause", type=float, default=5.0)
    args = parser.parse_args()
    evaluate(args.ground_truth, request_pause_seconds=args.request_pause)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
