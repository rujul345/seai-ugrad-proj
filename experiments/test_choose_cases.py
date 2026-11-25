from choose_cases import make_choose_cases
from evaluate import evaluate_choose


def test_choose_cases():
    data = make_choose_cases(1)

    assert len(data["train"]) == 318
    assert len(data["candidates"]) == 80
    assert len(data["true_scores"]) == 80

    for car in data["candidates"]:
        assert "Lbs-" not in car
        assert "Acc+" not in car
        assert "Mpg+" not in car

    # Simulate 10 valid inspections
    inspected = list(data["true_scores"])[:10]

    selected = max(
        inspected,
        key=lambda car_id: data["true_scores"][car_id]
    )

    scores = evaluate_choose(
        selected_id=selected,
        inspected_ids=inspected,
        true_scores=data["true_scores"],
        budget=10,
        objective="best"
    )

    assert scores["inspections"] == 10
    assert 0 <= scores["quality"] <= 1