from guess_cases import make_guess_cases
from evaluate import evaluate_guess


def test_guess_cases():
    data = make_guess_cases(1)

    assert len(data["train"]) == 318
    assert len(data["test"]) == 80
    assert len(data["actual_mpg"]) == 80

    # Check that actual MPG is hidden from test inputs
    for car in data["test"]:
        assert "Mpg+" not in car

    # Verify training and test records do not overlap
    train_ids = {car["car_id"] for car in data["train"]}
    test_ids = {car["car_id"] for car in data["test"]}

    assert train_ids.isdisjoint(test_ids)

    # Perfect predictions should produce perfect scores
    scores = evaluate_guess(
        data["actual_mpg"],
        data["actual_mpg"]
    )

    assert scores["mae"] == 0.0
    assert scores["accuracy"] == 1.0
    assert scores["balanced_accuracy"] == 1.0