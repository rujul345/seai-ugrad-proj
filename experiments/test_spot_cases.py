from spot_cases import make_spot_cases
from evaluate import evaluate_spot


def test_spot_cases():
    data = make_spot_cases(1)

    assert len(data["train"]) == 318
    assert len(data["incoming"]) == 80

    assert sum(data["actual_flags"]) == 8

    # Verify anomaly locations are reproducible
    second = make_spot_cases(1)

    assert data["incoming"] == second["incoming"]
    assert data["actual_flags"] == second["actual_flags"]

    # A perfect prediction should receive perfect scores
    scores = evaluate_spot(
        data["actual_flags"],
        data["actual_flags"]
    )

    assert scores["precision"] == 1.0
    assert scores["recall"] == 1.0
    assert scores["f1"] == 1.0