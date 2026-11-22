
from evaluate import (
    evaluate_remember,
    evaluate_guess,
    evaluate_certify,
    evaluate_flow,
    evaluate_blame,
    evaluate_justify,
    evaluate_choose,
    evaluate_fix,
    evaluate_spot,
    evaluate_race
)


def test_remember():
    result = evaluate_remember(
        best_ids=[1, 2],
        worst_ids=[3, 4],
        true_best=[1, 2],
        true_worst=[3, 4],
        k=2
    )
    assert result["best_precision"] == 1
    assert result["worst_precision"] == 1


def test_guess():
    result = evaluate_guess(
        actual=[20, 30, 40, 25],
        predicted=[20, 30, 40, 25]
    )
    assert result["mae"] == 0
    assert result["accuracy"] == 1


def test_certify():
    result = evaluate_certify(
        actual_decisions=[True, False, True],
        predicted_decisions=[True, False, True]
    )
    assert result["accuracy"] == 1
    assert result["false_positive_rate"] == 0


def test_flow():
    result = evaluate_flow(
        actual_mpg=[20, 40, 25],
        decisions=[False, True, False]
    )
    assert result["accuracy"] == 1
    assert result["failure_recall"] == 1


def test_blame():
    result = evaluate_blame(
        ["Lbs-", "Volume", "Clndrs"],
        ["Volume", "Lbs-", "Clndrs"]
    )
    assert result["top_k_overlap"] == 1


def test_justify():
    result = evaluate_justify(
        "reject",
        ["Lbs-", "Volume"],
        {
            "verdict": "reject",
            "features": ["Lbs-"],
            "reason": "The vehicle is unusually heavy."
        }
    )
    assert result["verdict_correct"] == 1
    assert result["evidence_precision"] == 1


def test_choose():
    result = evaluate_choose(
        selected_id=2,
        inspected_ids=[1, 2],
        true_scores={1: 0.4, 2: 0.9, 3: 0.7},
        budget=2
    )
    assert result["quality"] == 0.9
    assert result["inspections"] == 2


def test_fix():
    result = evaluate_fix(
        original_score=0.4,
        new_score=0.7,
        cost=0.1,
        target=0.6
    )
    assert result["target_met"] == 1
    assert round(result["improvement"], 2) == 0.3


def test_spot():
    result = evaluate_spot(
        actual_flags=[False, True, False],
        predicted_flags=[False, True, False]
    )
    assert result["f1"] == 1


def test_race():
    result = evaluate_race(
        actual=[20, 30],
        model_predictions=[21, 29],
        baseline_predictions=[25, 25]
    )
    assert result["model_mae"] == 1
    assert result["baseline_mae"] == 5
    assert result["improvement"] == 4
