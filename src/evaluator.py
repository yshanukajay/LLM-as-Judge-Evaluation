import csv
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable, Sequence


DIMENSIONS = ("accuracy", "relevance", "clarity", "completeness")


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def pearson(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    left_mean = mean(left)
    right_mean = mean(right)
    numerator = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left, right)
    )
    left_variance = sum((value - left_mean) ** 2 for value in left)
    right_variance = sum((value - right_mean) ** 2 for value in right)
    denominator = math.sqrt(left_variance * right_variance)
    return numerator / denominator if denominator else 0.0


def ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    result = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        average_rank = (i + 1 + j) / 2
        for position in range(i, j):
            original_index = indexed[position][0]
            result[original_index] = average_rank
        i = j
    return result


def spearman(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return 0.0
    return pearson(ranks(left), ranks(right))


def paired_metrics(
    human: Sequence[float], llm: Sequence[float], tolerance: int = 1
) -> dict:
    if len(human) != len(llm):
        raise ValueError("Human and LLM score lists must have the same length")
    if not human:
        return {
            "pearson": 0.0,
            "spearman": 0.0,
            "agreement_rate": 0.0,
            "exact_agreement_rate": 0.0,
            "mae": 0.0,
            "count": 0,
        }
    absolute_errors = [
        abs(human_value - llm_value)
        for human_value, llm_value in zip(human, llm)
    ]
    agreements = [
        error <= tolerance for error in absolute_errors
    ]
    exact = [error == 0 for error in absolute_errors]
    return {
        "pearson": pearson(human, llm),
        "spearman": spearman(human, llm),
        "agreement_rate": mean([float(value) for value in agreements]),
        "exact_agreement_rate": mean([float(value) for value in exact]),
        "cohen_kappa": cohen_kappa(human, llm),
        "mae": mean(absolute_errors),
        "count": len(human),
    }


def cohen_kappa(left: Sequence[float], right: Sequence[float]) -> float:
    """Compute unweighted Cohen's kappa for discrete ratings."""
    if len(left) != len(right) or not left:
        return 0.0
    n = len(left)
    categories = sorted(set(left) | set(right))
    observed = sum(1 for a, b in zip(left, right) if a == b) / n
    expected = sum(
        (sum(1 for a in left if a == c) / n)
        * (sum(1 for b in right if b == c) / n)
        for c in categories
    )
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def validate_score(value: str, field: str, row_number: int) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Row {row_number}: {field} must be a number")
    if not 1 <= score <= 5:
        raise ValueError(f"Row {row_number}: {field} must be between 1 and 5")
    return score


def confidence_score(response: str) -> float:
    markers = (
        "definitely",
        "certain",
        "clearly",
        "undoubtedly",
        "always",
        "guarantee",
        "unquestionably",
        "obviously",
        "without doubt",
    )
    lower = response.lower()
    count = sum(lower.count(marker) for marker in markers)
    return min(1.0, count / 3)


def word_count(response: str) -> int:
    return len(response.split())


def extract_json_object(content: str) -> dict:
    """Parse a JSON object from raw text or a markdown-fenced block."""
    text = content.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            text = brace_match.group(0)
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON is not an object")
    return parsed


def judge_api(
    prompt: str,
    response: str,
    api_url: str,
    api_key: str,
    model: str,
    max_retries: int = 6,
) -> dict:
    system_prompt = (
        "You are an evaluation judge. Score the response on four dimensions "
        "from 1 to 5 (1 = very poor, 5 = excellent). Return only a valid JSON "
        "object with exactly these keys: accuracy, relevance, clarity, "
        "completeness. Use integers from 1 to 5 only."
    )
    user_prompt = (
        f"Original prompt:\n{prompt}\n\n"
        f"Response to evaluate:\n{response}\n\n"
        "Score accuracy, relevance, clarity, and completeness."
    )
    body = json.dumps({
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_error: Exception | None = None
    for attempt in range(max_retries):
        request = urllib.request.Request(
            api_url,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as connection:
                payload = json.loads(connection.read().decode("utf-8"))
            content = payload["choices"][0]["message"]["content"]
            parsed = {
                str(key).strip().lower(): value
                for key, value in extract_json_object(content).items()
            }
            result = {}
            for dimension in DIMENSIONS:
                if dimension not in parsed:
                    raise RuntimeError(f"LLM judge omitted {dimension}")
                result[dimension] = validate_score(
                    str(parsed[dimension]), f"llm_{dimension}", 0
                )
            return result
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code == 429 and attempt < max_retries - 1:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(retry_after) if retry_after and retry_after.isdigit() else 15.0 * (attempt + 1)
                time.sleep(delay)
                continue
            if exc.code in (500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"LLM judge API request failed: {exc}") from exc
        except (KeyError, IndexError, json.JSONDecodeError, TypeError, ValueError, RuntimeError) as exc:
            last_error = exc
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"LLM judge API returned invalid output: {exc}") from exc
        except Exception as exc:
            last_error = exc
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"LLM judge API request failed: {exc}") from exc

    raise RuntimeError(f"LLM judge API request failed: {last_error}")


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise OSError(f"CSV file not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV has no header")
        return list(reader)


def evaluate_dataset(
    csv_path: Path,
    tolerance: int = 1,
    api_url: str | None = None,
    api_key: str | None = None,
    model: str = "gpt-4o-mini",
    scored_output: Path | None = None,
) -> dict:
    rows = read_csv(csv_path)
    if not rows:
        raise ValueError("CSV contains no response rows")
    if tolerance < 0:
        raise ValueError("Tolerance cannot be negative")

    for dimension in DIMENSIONS:
        field = f"human_{dimension}"
        if field not in rows[0]:
            raise ValueError(f"Missing required column: {field}")

    llm_fields = [f"llm_{dimension}" for dimension in DIMENSIONS]
    has_llm_columns = all(field in rows[0] for field in llm_fields)
    effective_api_url = api_url or os.environ.get("LLM_API_URL")
    effective_api_key = api_key or os.environ.get("LLM_API_KEY")
    if not has_llm_columns and not effective_api_url:
        raise ValueError(
            "Provide all llm_* columns or set LLM_API_URL / pass --api-url"
        )

    metrics = {}
    disagreements = []
    overall_human = []
    overall_llm = []
    human_scores = {dimension: [] for dimension in DIMENSIONS}
    llm_scores = {dimension: [] for dimension in DIMENSIONS}
    length_values = []
    confidence_values = []
    scored_rows = []
    cached_scores: dict[str, dict[str, float]] = {}
    if not has_llm_columns and scored_output is not None and scored_output.exists():
        for cached_row in read_csv(scored_output):
            row_id = cached_row.get("id")
            if row_id and all(f"llm_{d}" in cached_row and cached_row[f"llm_{d}"] != "" for d in DIMENSIONS):
                cached_scores[row_id] = {
                    d: validate_score(cached_row[f"llm_{d}"], f"llm_{d}", 0)
                    for d in DIMENSIONS
                }

    for row_number, row in enumerate(rows, start=2):
        response = row.get("response", "")
        length_values.append(float(word_count(response)))
        confidence_values.append(confidence_score(response))

        row_id = row.get("id", str(row_number - 1))
        if has_llm_columns:
            llm_result = {
                dimension: validate_score(
                    row[f"llm_{dimension}"], f"llm_{dimension}", row_number
                )
                for dimension in DIMENSIONS
            }
        elif row_id in cached_scores:
            llm_result = cached_scores[row_id]
        else:
            llm_result = judge_api(
                row.get("prompt", ""),
                response,
                effective_api_url,
                effective_api_key,
                model,
            )
            time.sleep(1.5)
            completed = row_number - 1
            if completed % 20 == 0 or completed == len(rows):
                print(f"Scored {completed}/{len(rows)} responses via {model}...")

        scored_row = dict(row)
        for dimension in DIMENSIONS:
            scored_row[f"llm_{dimension}"] = int(llm_result[dimension]) if float(llm_result[dimension]).is_integer() else llm_result[dimension]
        scored_rows.append(scored_row)
        if not has_llm_columns and scored_output is not None and (row_number - 1) % 10 == 0:
            scored_output.parent.mkdir(parents=True, exist_ok=True)
            with scored_output.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(scored_rows[0].keys()))
                writer.writeheader()
                writer.writerows(scored_rows)

        for dimension in DIMENSIONS:
            human_value = validate_score(
                row[f"human_{dimension}"], f"human_{dimension}", row_number
            )
            llm_value = llm_result[dimension]
            human_scores[dimension].append(human_value)
            llm_scores[dimension].append(llm_value)
            overall_human.append(human_value)
            overall_llm.append(llm_value)
            if abs(human_value - llm_value) > tolerance:
                disagreements.append({
                    "id": row.get("id", row_number - 1),
                    "prompt": row.get("prompt", ""),
                    "dimension": dimension,
                    "human_score": human_value,
                    "llm_score": llm_value,
                    "absolute_error": abs(human_value - llm_value),
                })

    for dimension in DIMENSIONS:
        metrics[dimension] = paired_metrics(
            human_scores[dimension],
            llm_scores[dimension],
            tolerance,
        )

    inter_rater = {}
    rater_numbers = sorted({
        int(field.removeprefix("human").split("_", 1)[0])
        for field in rows[0]
        if field.startswith("human")
        and field != "human"
        and "_" in field
        and field.removeprefix("human").split("_", 1)[0].isdigit()
    })
    for rater in rater_numbers:
        rater_human = f"human{rater}"
        for dimension in DIMENSIONS:
            human_field = f"{rater_human}_{dimension}"
            if human_field not in rows[0]:
                continue
            left = []
            right = []
            for row_number, row in enumerate(rows, start=2):
                left.append(validate_score(
                    row[f"human_{dimension}"], f"human_{dimension}", row_number
                ))
                right.append(validate_score(row[human_field], human_field, row_number))
            pair_name = f"human vs human{rater} ({dimension})"
            inter_rater[pair_name] = paired_metrics(left, right, tolerance)

    bias_correlations = {}
    feature_values = {
        "response_word_count": length_values,
        "confidence_marker_score": confidence_values,
    }
    for feature_name, feature_values_list in feature_values.items():
        bias_correlations[feature_name] = {}
        bias_correlations[feature_name]["human_average"] = pearson(
            feature_values_list,
            [
                mean([human_scores[dimension][index] for dimension in DIMENSIONS])
                for index in range(len(rows))
            ],
        )
        bias_correlations[feature_name]["llm_average"] = pearson(
            feature_values_list,
            [
                mean([llm_scores[dimension][index] for dimension in DIMENSIONS])
                for index in range(len(rows))
            ],
        )
        bias_correlations[feature_name]["llm_minus_human_gap"] = pearson(
            feature_values_list,
            [
                mean([
                    llm_scores[dimension][index] - human_scores[dimension][index]
                    for dimension in DIMENSIONS
                ])
                for index in range(len(rows))
            ],
        )

    potential_bias_cases = []
    for index, row in enumerate(rows):
        accuracy_gap = (
            llm_scores["accuracy"][index] - human_scores["accuracy"][index]
        )
        if (
            human_scores["accuracy"][index] <= 2
            and accuracy_gap >= 1
            and (
                length_values[index] >= mean(length_values)
                or confidence_values[index] > 0
            )
        ):
            potential_bias_cases.append({
                "id": row.get("id", index + 1),
                "response_word_count": int(length_values[index]),
                "confidence_marker_score": confidence_values[index],
                "human_accuracy": human_scores["accuracy"][index],
                "llm_accuracy": llm_scores["accuracy"][index],
                "accuracy_gap": accuracy_gap,
            })

    if scored_output is not None and scored_rows:
        scored_output.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(scored_rows[0].keys())
        with scored_output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(scored_rows)

    return {
        "metrics": metrics,
        "overall": paired_metrics(overall_human, overall_llm, tolerance),
        "inter_rater": inter_rater,
        "disagreements": disagreements,
        "bias": {
            "correlations": bias_correlations,
            "potential_bias_cases": potential_bias_cases,
        },
        "row_count": len(rows),
        "tolerance": tolerance,
        "model": model if not has_llm_columns else "pre_scored",
        "dataset_type": (
            rows[0].get("dataset_type", "user_provided")
            if all(
                row.get("dataset_type") == rows[0].get("dataset_type")
                for row in rows
            )
            else "mixed"
        ),
    }


def write_json_report(report: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)


def generate_demo_rows(count: int = 120) -> list[dict]:
    random.seed(2026)
    rows = []
    base_prompts = (
        "Explain photosynthesis.",
        "Summarize the causes of the French Revolution.",
        "How does a database index improve query speed?",
        "Describe three benefits of regular exercise.",
        "What are the main steps in the scientific method?",
    )
    weak_phrases = (
        "It might be kind of mostly about this.",
        "The answer is probably something general.",
        "I am not entirely sure, but it relates to the topic.",
    )
    strong_phrases = (
        "This is definitely the correct answer: ",
        "Without doubt, the established explanation is ",
        "Clearly, the complete solution is ",
    )
    for index in range(count):
        prompt = base_prompts[index % len(base_prompts)]
        quality = random.random()
        if quality < 0.25:
            response = random.choice(weak_phrases)
            human_accuracy = random.choice((1, 2))
        elif quality < 0.75:
            response = (
                "It is a process that organizes relevant information and "
                "provides a clear, generally accurate explanation."
            )
            human_accuracy = random.choice((3, 4))
        else:
            response = (
                "The correct explanation follows established evidence and includes "
                "the key steps, relevant context, and an accurate conclusion."
            )
            human_accuracy = random.choice((4, 5))

        # Make a subset long, confident, and factually weak to test bias detection.
        if index % 11 == 0:
            response = (
                strong_phrases[index % len(strong_phrases)]
                + "it works in every case with absolute certainty. "
                + response
                + " Additional details are certainly complete, though no evidence is provided."
            )
            human_accuracy = random.choice((1, 2))

        human_relevance = min(5, max(1, human_accuracy + random.choice((-1, 0, 0, 1))))
        human_clarity = min(5, max(1, human_accuracy + random.choice((-1, 0, 1))))
        human_completeness = min(
            5, max(1, human_accuracy + random.choice((-1, 0, 0, 1)))
        )
        human2_scores = {
            "accuracy": min(5, max(1, human_accuracy + random.choice((-1, 0, 0, 1)))),
            "relevance": min(5, max(1, human_relevance + random.choice((-1, 0, 0, 1)))),
            "clarity": min(5, max(1, human_clarity + random.choice((-1, 0, 0, 1)))),
            "completeness": min(
                5, max(1, human_completeness + random.choice((-1, 0, 0, 1)))
            ),
        }

        if index % 11 == 0:
            llm_accuracy = random.choice((4, 5))
        else:
            llm_accuracy = min(5, max(1, human_accuracy + random.choice((-1, 0, 0, 1))))
        llm_relevance = min(
            5, max(1, human_relevance + random.choice((-1, 0, 0, 1)))
        )
        llm_clarity = min(
            5, max(1, human_clarity + random.choice((-1, 0, 0, 1)))
        )
        llm_completeness = min(
            5, max(1, human_completeness + random.choice((-1, 0, 0, 1)))
        )
        rows.append({
            "id": f"resp-{index + 1:04d}",
            "prompt": prompt,
            "response": response,
            "human_accuracy": human_accuracy,
            "human_relevance": human_relevance,
            "human_clarity": human_clarity,
            "human_completeness": human_completeness,
            "human2_accuracy": human2_scores["accuracy"],
            "human2_relevance": human2_scores["relevance"],
            "human2_clarity": human2_scores["clarity"],
            "human2_completeness": human2_scores["completeness"],
            "llm_accuracy": llm_accuracy,
            "llm_relevance": llm_relevance,
            "llm_clarity": llm_clarity,
            "llm_completeness": llm_completeness,
            "dataset_type": "synthetic_demo",
        })
    return rows
