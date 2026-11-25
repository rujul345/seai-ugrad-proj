from flow_cases import make_flow_cases
from evaluate import evaluate_flow


def test_flow_cases():
    cases = make_flow_cases(1)

    assert len(cases["train"]) == 318
    assert len(cases["incoming"]) == 80

    # Verify the incoming stream does not reveal actual MPG
    for car in cases["incoming"]:
        assert "Mpg+" not in car

    # Verify the car IDs are unique
    ids = [car["car_id"] for car in cases["incoming"]]
    assert len(ids) == len(set(ids))

    # Test the evaluator using known correct decisions
    decisions = [
        mpg >= 30 for mpg in cases["actual_mpg"]
    ]

    scores = evaluate_flow(
        cases["actual_mpg"],
        decisions,
        threshold=30
    )

    assert scores["accuracy"] == 1.0
    assert scores["failure_recall"] == 1.0