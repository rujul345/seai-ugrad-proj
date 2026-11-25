from justify_cases import make_justify_cases
from evaluate import evaluate_justify


def test_justify_cases():
    data = make_justify_cases(1)

    assert len(data["train"]) == 318
    assert len(data["cases"]) == 80

    for case in data["cases"]:
        assert case["verdict"] in ["accept", "reject"]
        assert len(case["expected_features"]) == 2
        assert len(set(case["expected_features"])) == 2

        assert set(case["expected_features"]).issubset({
            "Lbs-", "Acc+", "Mpg+"
        })

    # Verify the scoring function on a correct output
    case = data["cases"][0]

    output = {
        "verdict": case["verdict"],
        "features": case["expected_features"],
        "reason": "These features support the verdict."
    }

    scores = evaluate_justify(
        case["verdict"],
        case["expected_features"],
        output
    )

    assert scores["verdict_correct"] == 1
    assert scores["evidence_precision"] == 1.0