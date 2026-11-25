from blame_cases import make_blame_cases
from evaluate import evaluate_blame


def test_blame_cases():
    data = make_blame_cases(1)

    assert len(data["train"]) == 318
    assert len(data["cases"]) == 80

    for case in data["cases"]:
        assert len(case["good_features"]) == 3
        assert len(case["poor_features"]) == 3

        assert set(case["good_features"]) == {
            "Lbs-", "Acc+", "Mpg+"
        }

        assert set(case["poor_features"]) == {
            "Lbs-", "Acc+", "Mpg+"
        }

    reference = data["cases"][0]["good_features"]

    scores = evaluate_blame(
        reference,
        reference,
        k=3
    )

    assert scores["top_k_overlap"] == 1.0