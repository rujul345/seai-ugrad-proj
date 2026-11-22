
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# 1. Remember: compare selected IDs to reference rankings
def evaluate_remember(best_ids, worst_ids, true_best, true_worst, k=10):
    if len(best_ids) != k or len(worst_ids) != k:
        raise ValueError("Remember must return exactly k IDs per list")

    if len(set(best_ids)) != k or len(set(worst_ids)) != k:
        raise ValueError("Remember returned duplicate IDs")

    best_precision = len(set(best_ids) & set(true_best)) / k
    worst_precision = len(set(worst_ids) & set(true_worst)) / k

    return {
        "best_precision": best_precision,
        "worst_precision": worst_precision
    }


# 2. Guess: evaluate MPG and 30 MPG classification
def evaluate_guess(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError("Incorrect number of predictions")

    if not np.isfinite(predicted).all():
        raise ValueError("Predictions contain invalid values")

    actual_good = actual >= 30
    predicted_good = predicted >= 30

    return {
        "mae": mean_absolute_error(actual, predicted),
        "accuracy": accuracy_score(actual_good, predicted_good),
        "balanced_accuracy": balanced_accuracy_score(
            actual_good, predicted_good
        )
    }


# 3. Certify: compare decisions against reference decisions
def evaluate_certify(actual_decisions, predicted_decisions):
    actual = np.asarray(actual_decisions, dtype=bool)
    predicted = np.asarray(predicted_decisions, dtype=bool)

    if len(actual) != len(predicted):
        raise ValueError("Incorrect number of certification decisions")

    return {
        "accuracy": accuracy_score(actual, predicted),
        "false_positive_rate": (
            np.sum(predicted & ~actual) / max(1, np.sum(~actual))
        )
    }


# 4. Flow: predict whether incoming cars meet the MPG target
def evaluate_flow(actual_mpg, decisions, threshold=30):
    actual = np.asarray(actual_mpg, dtype=float)
    decisions = np.asarray(decisions, dtype=bool)

    if len(actual) != len(decisions):
        raise ValueError("Incorrect number of streaming decisions")

    meets = actual >= threshold

    return {
        "accuracy": accuracy_score(meets, decisions),
        "failure_recall": recall_score(
            ~meets, ~decisions, zero_division=0
        )
    }


# 5. Blame: compare feature rankings with reference features
def evaluate_blame(reference_features, predicted_features, k=3):
    expected = set(reference_features[:k])
    predicted = list(predicted_features[:k])

    if len(predicted) != len(set(predicted)):
        raise ValueError("Duplicate feature names")

    return {
        "top_k_overlap": len(expected & set(predicted)) / k
    }


# 6. Justify: check verdict and supporting feature names
def evaluate_justify(expected_verdict, expected_features, output):
    if not isinstance(output, dict):
        raise ValueError("Justify must return a dictionary")

    features = output["features"]

    return {
        "verdict_correct": int(
            output["verdict"] == expected_verdict
        ),
        "evidence_precision": (
            len(set(features) & set(expected_features))
            / max(1, len(set(features)))
        )
    }


# 7. Choose: score selected car and enforce inspection budget
def evaluate_choose(selected_id, inspected_ids, true_scores,
                    budget, objective="best"):
    if len(inspected_ids) > budget:
        raise ValueError("Test-drive budget exceeded")

    if len(set(inspected_ids)) != len(inspected_ids):
        raise ValueError("Duplicate inspections")

    if selected_id not in inspected_ids:
        raise ValueError("Selected car was never inspected")

    if selected_id not in true_scores:
        raise ValueError("Unknown selected car")

    score = true_scores[selected_id]

    if objective == "best":
        quality = score
    elif objective == "worst":
        quality = 1 - score
    else:
        raise ValueError("Unknown objective")

    return {
        "quality": quality,
        "inspections": len(inspected_ids)
    }


# 8. Fix: evaluate externally computed results
def evaluate_fix(original_score, new_score, cost, target):
    if not np.isfinite([original_score, new_score, cost]).all():
        raise ValueError("Invalid repair measurement")

    if cost < 0:
        raise ValueError("Cost cannot be negative")

    improvement = new_score - original_score

    return {
        "improvement": improvement,
        "target_met": int(new_score >= target),
        "change_cost": cost
    }


# 9. Spot: compare anomaly flags with known anomaly labels
def evaluate_spot(actual_flags, predicted_flags):
    actual = np.asarray(actual_flags, dtype=bool)
    predicted = np.asarray(predicted_flags, dtype=bool)

    if len(actual) != len(predicted):
        raise ValueError("Incorrect number of anomaly decisions")

    return {
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "f1": f1_score(
            actual, predicted, zero_division=0
        )
    }


# 10. Race: compare predictive error against a baseline
def evaluate_race(actual, model_predictions, baseline_predictions):
    actual = np.asarray(actual, dtype=float)
    model_predictions = np.asarray(model_predictions, dtype=float)
    baseline_predictions = np.asarray(baseline_predictions, dtype=float)

    if (len(actual) != len(model_predictions)
            or len(actual) != len(baseline_predictions)):
        raise ValueError("Prediction lengths do not match")

    model_mae = mean_absolute_error(actual, model_predictions)
    baseline_mae = mean_absolute_error(actual, baseline_predictions)

    return {
        "model_mae": model_mae,
        "baseline_mae": baseline_mae,
        "improvement": baseline_mae - model_mae
    }