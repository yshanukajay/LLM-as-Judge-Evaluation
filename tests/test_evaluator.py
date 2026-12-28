import csv
import tempfile
import unittest
from pathlib import Path

from src.evaluator import (
    cohen_kappa,
    evaluate_dataset,
    extract_json_object,
    generate_demo_rows,
    paired_metrics,
    pearson,
    ranks,
    spearman,
)


class MetricTests(unittest.TestCase):
    def test_perfect_correlation(self):
        values = [1, 2, 3, 4, 5]
        self.assertAlmostEqual(pearson(values, values), 1.0)
        self.assertAlmostEqual(spearman(values, values), 1.0)

    def test_spearman_handles_ties(self):
        self.assertEqual(ranks([2, 1, 2, 1]), [3.5, 1.5, 3.5, 1.5])

    def test_paired_metrics_mae_and_agreement(self):
        result = paired_metrics([1, 2, 5], [2, 2, 3], tolerance=1)
        self.assertAlmostEqual(result["mae"], 1.0)
        self.assertAlmostEqual(result["agreement_rate"], 2 / 3)
        self.assertAlmostEqual(result["exact_agreement_rate"], 1 / 3)

    def test_cohen_kappa(self):
        self.assertAlmostEqual(cohen_kappa([1, 2, 3, 4], [1, 2, 3, 4]), 1.0)

    def test_extract_json_object_from_markdown_fence(self):
        raw = '```json\n{"accuracy": 4, "relevance": 5, "clarity": 4, "completeness": 3}\n```'
        parsed = extract_json_object(raw)
        self.assertEqual(parsed["accuracy"], 4)
        self.assertEqual(parsed["relevance"], 5)

    def test_demo_dataset_is_evaluable(self):
        rows = generate_demo_rows(120)
        self.assertEqual(len(rows), 120)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "responses.csv"
            fieldnames = list(rows[0].keys())
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            report = evaluate_dataset(path)
        self.assertEqual(report["row_count"], 120)
        self.assertIn("bias", report)
        self.assertEqual(report["dataset_type"], "synthetic_demo")
        self.assertEqual(len(report["inter_rater"]), 4)


if __name__ == "__main__":
    unittest.main()
