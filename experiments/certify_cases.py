import pandas as pd
from data_utils import load_split
from reference_stats import same


def make_certify_cases(trial):
    train, test = load_split(trial)

    # Use held-out test cars for competency evaluation
    auto = test.copy()

    # Calculate a reference score
    weight = 1 - (
        (auto["Lbs-"] - auto["Lbs-"].min())
        / (auto["Lbs-"].max() - auto["Lbs-"].min())
    )

    acc = (
        (auto["Acc+"] - auto["Acc+"].min())
        / (auto["Acc+"].max() - auto["Acc+"].min())
    )

    mpg = (
        (auto["Mpg+"] - auto["Mpg+"].min())
        / (auto["Mpg+"].max() - auto["Mpg+"].min())
    )

    auto["score"] = (weight + acc + mpg) / 3

    cases = []

    # Case 1: Two disjoint random groups
    sample = auto["score"].sample(
        n=60, random_state=42 + trial
    ).tolist()

    cases.append({
        "name": "random_groups",
        "group_a": sample[:30],
        "group_b": sample[30:]
    })

    # Case 2: High-scoring versus low-scoring
    sorted_scores = auto["score"].sort_values()

    cases.append({
        "name": "best_vs_worst",
        "group_a": sorted_scores.tail(30).tolist(),
        "group_b": sorted_scores.head(30).tolist()
    })

    # Case 3: Randomly divide the top 60
    top_scores = sorted_scores.tail(60)

    shuffled_top = top_scores.sample(
        frac=1, random_state=100 + trial
    ).tolist()

    cases.append({
        "name": "two_good_groups",
        "group_a": shuffled_top[:30],
        "group_b": shuffled_top[30:]
    })

    # Independently compute expected answers
    for case in cases:
        case["different"] = not same(
            case["group_a"],
            case["group_b"]
        )

    return cases


if __name__ == "__main__":
    cases = make_certify_cases(1)

    for case in cases:
        print(case["name"])
        print("Group A:", len(case["group_a"]))
        print("Group B:", len(case["group_b"]))
        print("Reference different:", case["different"])
        print()