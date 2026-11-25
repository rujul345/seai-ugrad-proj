import numpy as np
from sklearn.linear_model import LinearRegression

from data_utils import load_split, to_records


FEATURES = ["Clndrs", "Volume", "Model", "Lbs-", "Acc+"]


def make_race_cases(trial):
    train, test = load_split(trial)

    actual_mpg = test["Mpg+"].tolist()

    # Weak baseline: training-set average MPG
    average_mpg = train["Mpg+"].mean()

    weak_predictions = [
        float(average_mpg)
        for _ in range(len(test))
    ]

    # Strong baseline: linear regression
    model = LinearRegression()
    model.fit(train[FEATURES], train["Mpg+"])

    strong_predictions = model.predict(
        test[FEATURES]
    ).tolist()

    return {
        "train": to_records(train),
        "test": to_records(test.drop(columns=["Mpg+"])),
        "actual_mpg": actual_mpg,
        "weak_predictions": weak_predictions,
        "strong_predictions": strong_predictions,
    }


if __name__ == "__main__":
    data = make_race_cases(1)

    print("Training cars:", len(data["train"]))
    print("Test cars:", len(data["test"]))
    print("Weak predictions:", len(data["weak_predictions"]))
    print("Strong predictions:", len(data["strong_predictions"]))
    print(
        "Test MPG hidden:",
        "Mpg+" not in data["test"][0]
    )