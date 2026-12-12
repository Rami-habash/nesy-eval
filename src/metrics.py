"""Calculate evaluation metrics from loaded paper results."""

#==================================================#
# Load outputs and use helpers below to calculate metrics
#==================================================#

def load_and_calculate_results(outputs, model, price_table):
    """Calculate scores, token totals, and estimated costs for each method."""
    prices = price_table.get(model)
    results = {}
    for method, output in outputs.items():
        rows = output["rows"]
        usage_rows = output["usage_rows"]
        result = classification_metrics(rows)
        result.update(answer_metrics(rows))
        has_usage = bool(usage_rows) and all(
            isinstance(row.get("usage"), dict)
            and all(key in row["usage"] for key in ("in", "out"))
            for row in usage_rows
        )
        tokens = compute_tokens(usage_rows)
        cost_attribution_complete = output["cost_attribution_complete"]
        usage_complete = has_usage and cost_attribution_complete
        solver_failures = sum(row["status"] in ("parsing error", "execution error")
                              for row in rows)
        result.update({
            "predictions_file": output["predictions_file"],
            "usage_files": output["usage_files"],
            "sample_ids": [row["id"] for row in rows],
            "rows": rows,
            "tokens": tokens if any(row.get("usage") for row in usage_rows) else
                      dict.fromkeys(tokens, None),
            # Missing stage usage cannot be recovered from the final answer text.
            "estimated_cost_usd": compute_price(tokens, prices)
                                  if usage_complete and prices is not None else None,
            "usage_complete": usage_complete,
            "cost_attribution_complete": cost_attribution_complete,
            "cost_basis": "Translation + triggered CoT" if method == "logiclm" else "All generated stages",
            "missing": output["missing"],
            "solver_failures": solver_failures,
            "fallback_count": solver_failures if method == "logiclm" else None,
            "fallback_rate": solver_failures / len(rows) if method == "logiclm" and rows else None,
        })
        results[method] = result
    return results # Return metrics results file

#==================================================#
# Calculation Helpers
#==================================================#

# Sandard classification metrics
def classification_metrics(rows):
    labels = ["True", "False", "Unknown"]
    matrix = {actual: {pred: 0 for pred in labels} for actual in labels}
    for row in rows:
        actual, predicted = row["label"], row["label-AI"]
        if predicted in labels:
            matrix[actual][predicted] += 1
    per_label = {}
    for label in labels:
        # Measurements
        true_positives = matrix[label][label]
        # Unanswered examples still count toward gold support and reduce recall.
        support = sum(row.get("label") == label for row in rows)
        predicted_count = sum(matrix[actual][label] for actual in labels)
        precision = true_positives / predicted_count if predicted_count else 0.0
        recall = true_positives / support if support else 0.0
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "support": support,
        }

    correct = sum(matrix[label][label] for label in labels)

    # All reported metrics:
    return {
        "total": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows) if rows else None,
        "unanswered": sum(row.get("label-AI") not in labels for row in rows),
        "invalid_ground_truth": 0,
        "confusion_matrix": matrix,
        "confusion_matrix_axes": {"rows": "actual", "columns": "predicted"},
        "per_label": per_label,
        "macro_average": {
            metric: sum(per_label[label][metric] for label in labels) / len(labels)
            for metric in ("precision", "recall", "f1")
        },
    }

# Metrics relate to the answer and unknown rates
def answer_metrics(rows):
    """Calculate Unknown and True/False prediction rates from rows."""
    definite = sum(row["label-AI"] in ("True", "False") for row in rows)
    definite_correct = sum(row["label-AI"] in ("True", "False")
                           and row["label-AI"] == row["label"] for row in rows)
    unknown = sum(row["label-AI"] == "Unknown" for row in rows)
    unknown_correct = sum(row["label"] == "Unknown" and row["label-AI"] == "Unknown"
                          for row in rows)
    actual_unknown = sum(row["label"] == "Unknown" for row in rows)
    total = len(rows)

    # calculate and return metrics
    return {
        "definite_answer_accuracy": definite_correct / definite if definite else None,
        "definite_answer_rate": definite / total if total else None,
        "unknown_precision": unknown_correct / unknown if unknown else None,
        "unknown_recall": unknown_correct / actual_unknown if actual_unknown else None,
    }


# computes total tokens used in the supplied rows
def compute_tokens(rows):
    """Sum saved token usage."""
    totals = {"input": 0, "cached_input": 0, "cache_write": 0, "output": 0, "reasoning": 0}
    for row in rows:
        usage = row.get("usage") or {}
        totals["input"] += usage.get("in", 0)
        totals["cached_input"] += usage.get("cached", 0)
        # Old logs did not capture writes; missing counts must not become zero.
        if usage.get("cache_write") is None:
            totals["cache_write"] = None
        elif totals["cache_write"] is not None:
            totals["cache_write"] += usage["cache_write"]
        totals["output"] += usage.get("out", 0)
        totals["reasoning"] += usage.get("reasoning", 0)
    return totals


def compute_price(tokens, prices):
    """Compute cost using rates per million tokens."""
    if tokens["cache_write"] is None:
        return None
    input_rate, cached_input_rate, cache_write_rate, output_rate = prices
    uncached_input = tokens["input"] - tokens["cached_input"] - tokens["cache_write"]
    input_cost = uncached_input * input_rate
    cached_input_cost = tokens["cached_input"] * cached_input_rate
    cache_write_cost = tokens["cache_write"] * cache_write_rate
    output_cost = tokens["output"] * output_rate
    total_cost_usd = (input_cost + cached_input_cost + cache_write_cost + output_cost) / 1e6
    return total_cost_usd
