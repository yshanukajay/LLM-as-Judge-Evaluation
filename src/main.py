#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from pathlib import Path

try:
    from .evaluator import (
        DIMENSIONS,
        evaluate_dataset,
        generate_demo_rows,
        write_json_report,
    )
except ImportError:
    from evaluator import (
        DIMENSIONS,
        evaluate_dataset,
        generate_demo_rows,
        write_json_report,
    )


def generate_sample(output: Path, count: int) -> None:
    rows = generate_demo_rows(count)
    fieldnames = [
        "id",
        "prompt",
        "response",
        "human_accuracy",
        "human_relevance",
        "human_clarity",
        "human_completeness",
        "human2_accuracy",
        "human2_relevance",
        "human2_clarity",
        "human2_completeness",
        "llm_accuracy",
        "llm_relevance",
        "llm_clarity",
        "llm_completeness",
        "dataset_type",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated {len(rows)} demo responses at {output}")


def parser() -> argparse.ArgumentParser:
    program = argparse.ArgumentParser(
        description="Compare human and LLM evaluations of model responses."
    )
    subparsers = program.add_subparsers(dest="command", required=True)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a CSV dataset")
    evaluate.add_argument("csv_file", type=Path)
    evaluate.add_argument("--json-output", type=Path)
    evaluate.add_argument("--tolerance", type=int, default=1)
    evaluate.add_argument("--disagreements-output", type=Path)
    evaluate.add_argument(
        "--api-url",
        default=None,
        help="OpenAI-compatible chat completions URL",
    )
    evaluate.add_argument("--api-key", default=None)
    evaluate.add_argument("--model", default="gpt-4o-mini")
    evaluate.add_argument(
        "--scored-output",
        type=Path,
        default=None,
        help="Optional path to save CSV with LLM judge scores",
    )

    sample = subparsers.add_parser(
        "generate-sample", help="Generate a 120-response demo CSV"
    )
    sample.add_argument("output", type=Path, nargs="?", default=Path("sample_responses.csv"))
    sample.add_argument("--count", type=int, default=120)
    return program


def print_report(report: dict) -> None:
    print("\nLLM vs Human Evaluation Report")
    print("=" * 32)
    for dimension in DIMENSIONS:
        metrics = report["metrics"][dimension]
        print(
            f"{dimension.title():12} "
            f"Pearson={metrics['pearson']:>5.3f} "
            f"Spearman={metrics['spearman']:>5.3f} "
            f"Agreement={metrics['agreement_rate']:>6.1%} "
            f"MAE={metrics['mae']:>5.3f}"
        )

    print("\nOverall")
    print(
        f"  Pearson={report['overall']['pearson']:.3f} "
        f"Spearman={report['overall']['spearman']:.3f}"
    )
    print(f"  Agreement={report['overall']['agreement_rate']:.1%}")
    print(f"  Mean Absolute Error={report['overall']['mae']:.3f}")
    print(f"  Disagreement cases={len(report['disagreements'])}")

    if report["inter_rater"]:
        print("\nHuman Inter-Rater Agreement")
        for pair, metrics in report["inter_rater"].items():
            print(
                f"  {pair}: agreement={metrics['agreement_rate']:.1%}, "
                f"MAE={metrics['mae']:.3f}"
            )

    if report["dataset_type"] == "synthetic_demo":
        print("\nNOTE: This report uses synthetic demonstration data, not real evaluations.")

    print("\nBias Analysis")
    for feature, values in report["bias"]["correlations"].items():
        print(f"  {feature}:")
        for target, value in values.items():
            print(f"    vs {target}: Pearson={value:.3f}")
    print(
        "  Potential long/confident incorrect-preference cases="
        f"{len(report['bias']['potential_bias_cases'])}"
    )


def main() -> int:
    args = parser().parse_args()
    if args.command == "generate-sample":
        generate_sample(args.output, args.count)
        return 0

    try:
        report = evaluate_dataset(
            args.csv_file,
            tolerance=args.tolerance,
            api_url=args.api_url,
            api_key=args.api_key,
            model=args.model,
            scored_output=args.scored_output,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print_report(report)
    if args.json_output:
        write_json_report(report, args.json_output)
        print(f"\nJSON report written to {args.json_output}")
    if args.disagreements_output:
        args.disagreements_output.parent.mkdir(parents=True, exist_ok=True)
        with args.disagreements_output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "id",
                    "prompt",
                    "dimension",
                    "human_score",
                    "llm_score",
                    "absolute_error",
                ],
            )
            writer.writeheader()
            writer.writerows(report["disagreements"])
        print(f"Disagreements written to {args.disagreements_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
