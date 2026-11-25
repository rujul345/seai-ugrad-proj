from data_utils import load_split, to_records

GOALS = ["Lbs-", "Acc+", "Mpg+"]


def make_choose_cases(trial):
    train, test = load_split(trial)

    minimums = train[GOALS].min()
    maximums = train[GOALS].max()

    true_scores = {}

    for _, car in test.iterrows():
        values = []

        for feature in GOALS:
            spread = maximums[feature] - minimums[feature]

            if spread == 0:
                value = 0.5
            else:
                value = (car[feature] - minimums[feature]) / spread

            if feature == "Lbs-":
                value = 1 - value

            values.append(value)

        true_scores[int(car["car_id"])] = sum(values) / 3

    # Hide the goal columns for candidate cars
    candidates = to_records(test.drop(columns=GOALS))

    return {
        "train": to_records(train),
        "candidates": candidates,
        "true_scores": true_scores,
        "budget": 10
    }


if __name__ == "__main__":
    data = make_choose_cases(1)

    print("Training cars:", len(data["train"]))
    print("Candidate cars:", len(data["candidates"]))
    print("Reference scores:", len(data["true_scores"]))
    print("Budget:", data["budget"])