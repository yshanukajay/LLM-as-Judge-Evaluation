# Implementation Plan

## Goal

Build a lightweight Python CLI that compares human and LLM judgments for at least
100 model responses. The project will report standard agreement metrics and
investigate length and confidence bias.

## Inputs

- A CSV file containing `id`, `prompt`, `response`, and one human score column for
  each dimension:
  `human_accuracy`, `human_relevance`, `human_clarity`, and
  `human_completeness`.
- Optional human rater columns named `human2_accuracy`, `human2_relevance`, etc.
- Optional LLM score columns named `llm_accuracy`, `llm_relevance`,
  `llm_clarity`, and `llm_completeness`.
- An optional OpenAI-compatible API can generate LLM scores when API columns are
  absent.

## Modules

1. `evaluator.py`
   - Validate input rows and score ranges.
   - Query an OpenAI-compatible judge API.
   - Calculate Pearson and Spearman correlation.
   - Calculate exact/tolerance agreement rate and mean absolute error.
   - Calculate pairwise inter-rater agreement.
   - Detect disagreements and analyze length/confidence bias.

2. `main.py`
   - `evaluate` command: score a CSV and write JSON/text reports.
   - `generate-sample` command: create a reproducible 120-response demo CSV.

3. Tests
   - Unit-test metric calculations and CSV/report behavior.

## Metrics

- Pearson correlation for paired human/LLM scores.
- Spearman rank correlation.
- Exact agreement and agreement within one point (configurable tolerance).
- Mean absolute error.
- Inter-rater agreement across each pair of human raters when available.
- Disagreement cases with the human and LLM values.

## Bias Analysis

- Measure response word length and a heuristic confidence signal.
- Report Pearson correlations between length/confidence and both judge and human
  scores.
- Report correlations between length/confidence and the LLM-minus-human gap.
- Identify long or confident responses that receive low human accuracy but high
  LLM accuracy, as potential incorrect-but-preferred answers.

## Validation

- Run unit tests.
- Generate 120 synthetic responses.
- Evaluate the demo data and verify expected JSON/console output.

