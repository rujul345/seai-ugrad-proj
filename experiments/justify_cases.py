from data_utils import load_split, to_records

FEATURES = ["Lbs-", "Acc+", "Mpg+"]


def make_justify_cases(trial):
    train, test = load_split(trial)

    minimums = train[FEATURES].min()
    maximums = train[FEATURES].max()

    cases = []

    for _, car in test.iterrows():
        contributions = {}

        for feature in FEATURES:
            spread = maximums[feature] - minimums[feature]

            if spread == 0:
                value = 0.5
            else:
                value = (
                    car[feature] - minimums[feature]
                ) / spread

            # Lower weight is better
            if feature == "Lbs-":
                value = 1 - value

            contributions[feature] = value

        score = sum(contributions.values()) / 3

        # Fixed reference decision
        verdict = "accept" if score >= 0.5 else "reject"

        if verdict == "accept":
            features = sorted(
                FEATURES,
                key=lambda f: contributions[f],
                reverse=True
            )
        else:
            features = sorted(
                FEATURES,
                key=lambda f: contributions[f]
            )

        cases.append({
            "car": car.to_dict(),
            "verdict": verdict,
            "expected_features": features[:2],
            "score": score
        })

    return {
        "train": to_records(train),
        "cases": cases
    }


if __name__ == "__main__":
    data = make_justify_cases(1)

    accepted = sum(
        case["verdict"] == "accept"
        for case in data["cases"]
    )

    rejected = len(data["cases"]) - accepted

    print("Training cars:", len(data["train"]))
    print("Total cases:", len(data["cases"]))
    print("Accept cases:", accepted)
    print("Reject cases:", rejected)