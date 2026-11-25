from data_utils import load_split, to_records


FEATURES = ["Lbs-", "Acc+", "Mpg+"]


def make_blame_cases(trial):
    train, test = load_split(trial)

    # Use training data to establish reference ranges
    minimums = train[FEATURES].min()
    maximums = train[FEATURES].max()
    averages = train[FEATURES].mean()

    cases = []

    for _, car in test.iterrows():
        contributions = {}

        for feature in FEATURES:
            spread = maximums[feature] - minimums[feature]

            if spread == 0:
                contribution = 0
            else:
                contribution = (
                    (car[feature] - averages[feature]) / spread
                )

            # Lower weight is better
            if feature == "Lbs-":
                contribution = -contribution

            contributions[feature] = contribution

        # Good performance: largest positive contributions
        good_features = sorted(
            FEATURES,
            key=lambda f: contributions[f],
            reverse=True
        )

        # Poor performance: largest negative contributions
        poor_features = sorted(
            FEATURES,
            key=lambda f: contributions[f]
        )

        cases.append({
            "car": car.to_dict(),
            "good_features": good_features,
            "poor_features": poor_features
        })

    return {
        "train": to_records(train),
        "cases": cases
    }


if __name__ == "__main__":
    data = make_blame_cases(1)

    print("Training cars:", len(data["train"]))
    print("Blame cases:", len(data["cases"]))
    print("First good ranking:", data["cases"][0]["good_features"])
    print("First poor ranking:", data["cases"][0]["poor_features"])