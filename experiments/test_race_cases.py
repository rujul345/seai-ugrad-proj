import numpy as np

from race_cases import make_race_cases
from evaluate import evaluate_race


def test_race_cases():
    data = make_race_cases(1)

    assert len(data["train"]) == 318
    assert len(data["test"]) == 80

    assert len(data["actual_mpg"]) == 80
    assert len(data["weak_predictions"]) == 80
    assert len(data["strong_predictions"]) == 80

    for car in data["test"]:
        assert "Mpg+" not in car

    assert np.isfinite(data["weak_predictions"]).all()
    assert np.isfinite(data["strong_predictions"]).all()

    # Perfect predictions should have no error
    scores = evaluate_race(
        data["actual_mpg"],
        data["actual_mpg"],
        data["weak_predictions"]
    )

    assert scores["model_mae"] == 0
    assert scores["improvement"] >= 0


def test_race_reproducible():
    first = make_race_cases(1)
    second = make_race_cases(1)

    assert first["weak_predictions"] == second["weak_predictions"]
    assert np.allclose(
        first["strong_predictions"],
        second["strong_predictions"]
    )