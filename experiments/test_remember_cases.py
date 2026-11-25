from remember_cases import make_remember_cases
from evaluate import evaluate_remember


def test_remember_cases():
    data = make_remember_cases(1)

    assert len(data["train"]) == 318
    assert len(data["true_best"]) == 10
    assert len(data["true_worst"]) == 10

    assert len(set(data["true_best"])) == 10
    assert len(set(data["true_worst"])) == 10

    # All reference IDs must belong to training data
    train_ids = {
        car["car_id"] for car in data["train"]
    }

    assert set(data["true_best"]).issubset(train_ids)
    assert set(data["true_worst"]).issubset(train_ids)

    # Correct rankings should score perfectly
    scores = evaluate_remember(
        data["true_best"],
        data["true_worst"],
        data["true_best"],
        data["true_worst"]
    )

    assert scores["best_precision"] == 1.0
    assert scores["worst_precision"] == 1.0