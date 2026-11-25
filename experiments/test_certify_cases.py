from certify_cases import make_certify_cases
from evaluate import evaluate_certify


def test_certify_reference():
    cases = make_certify_cases(1)

    actual = [case["different"] for case in cases]

    assert len(actual) == 3
    assert actual == [False, True, False]

    scores = evaluate_certify(actual, actual)

    assert scores["accuracy"] == 1.0
    assert scores["false_positive_rate"] == 0.0