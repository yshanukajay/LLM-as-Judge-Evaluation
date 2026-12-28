# LLM-as-Judge Evaluation

A lightweight Python project that compares human ratings with ratings from an
LLM judge across 100+ responses. It requires only the Python standard library.

> **Demo data warning:** The bundled 120-row dataset uses synthetic responses
> and generated scores for both human raters and the LLM judge. It demonstrates
> the workflow only; it is not a real human study or a live LLM evaluation.

## Features

- Human-vs-LLM comparison for:
  - Accuracy
  - Relevance
  - Clarity
  - Completeness
- Pearson and Spearman correlation
- Exact agreement and agreement within a configurable score tolerance
- Mean Absolute Error
- Optional human inter-rater agreement
- CSV disagreement report
- Length and confidence-marker bias investigation

## Quick Start

No package installation is required.

Generate 120 demo responses:

```powershell
python src/main.py generate-sample data/sample_responses.csv --count 120
```

Evaluate the demo:

```powershell
python src/main.py evaluate data/sample_responses.csv --json-output reports/report.json --disagreements-output reports/disagreements.csv
```

Run tests:

```powershell
python -m unittest discover -s tests -v
```

## Your Data

The CSV must contain:

```text
id,prompt,response,
human_accuracy,human_relevance,human_clarity,human_completeness,
human2_accuracy,human2_relevance,human2_clarity,human2_completeness,
llm_accuracy,llm_relevance,llm_clarity,llm_completeness
```

Scores should be numeric from 1 to 5. If LLM score columns are not present, pass
an OpenAI-compatible chat completions URL:

```powershell
$env:LLM_API_URL="https://api.openai.com/v1/chat/completions"
$env:LLM_API_KEY="your-api-key"
python src/main.py evaluate data/responses.csv --model gpt-4o-mini `
  --json-output reports/report.json `
  --disagreements-output reports/disagreements.csv
```

You can instead pass `--api-url` and `--api-key` directly.
Keep API keys private; do not include them in submitted files or source control.

## Optional Human Inter-Rater Columns

To compare multiple human raters, add columns such as:

```text
human2_accuracy,human2_relevance,human2_clarity,human2_completeness
```

The report includes pairwise agreement and MAE for each available dimension.
The demo file includes a second synthetic rater to exercise these metrics; for
real inter-rater results, replace those columns with independently collected
ratings from an actual second rater.

## Bias Investigation

The bias section reports correlations for:

- Response word count
- A heuristic confidence-marker score
- Human average score
- LLM average score
- LLM-minus-human gap

It also lists cases where a response has low human accuracy, a higher LLM
accuracy score, and is long or uses confidence markers. These are signals for
manual review, not proof that the LLM is biased.

The demo's LLM scores are generated for reproducibility, not produced by a live
LLM. To evaluate an actual judge, collect human ratings, omit the `llm_*` score
columns, configure `LLM_API_URL` and `LLM_API_KEY`, and run the evaluation on
that dataset.

## Deliverables for Supervisor

For a complete project submission, provide:

1. **Project source and run instructions** — submit the project folder (or a ZIP)
   containing `src/`, `tests/`, `README.md`, and `.gitignore`.
2. **Evaluation dataset** — a CSV with at least 100 actual responses, prompts,
   and human scores for all four dimensions. Include the evaluator's scores
   (or document how the LLM judge was run). Use real study data for conclusions;
   the bundled sample is synthetic demonstration data.
3. **Results report** — submit `reports/report.json` and a short human-readable
   summary of the key correlations, agreement rates, MAE, inter-rater agreement
   (if multiple human raters were used), and bias findings.
4. **Disagreement cases** — submit `reports/disagreements.csv` and explain a few
   representative differences between human and LLM judgments.
5. **Methodology and limitations** — document the rating scale, human-rater
   procedure, LLM/provider and model used, prompt/settings, missing-data handling,
   and limitations of the confidence-marker heuristic.
6. **Verification evidence** — include the test result and the command used to
   run the evaluation.

The included `data/sample_responses.csv` and generated reports demonstrate the
workflow only. Clearly label them as synthetic; they are not evidence of
evaluation on real responses. Do not submit API credentials.
