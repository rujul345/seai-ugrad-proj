import random
from data_utils import load_split, to_records

FEATURES = ["Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+"]


def make_spot_cases(trial):
    train, test = load_split(trial)

    incoming = to_records(test.copy())
    actual_flags = [False] * len(incoming)

    rng = random.Random(1000 + trial)

    # Modify 8 cars: 4 unusual weights and 4 suspicious MPG values
    selected = rng.sample(range(len(incoming)), 8)

    for index in selected[:4]:
        incoming[index]["Lbs-"] = 10000
        actual_flags[index] = True

    for index in selected[4:]:
        incoming[index]["Mpg+"] = 150
        actual_flags[index] = True

    return {
        "train": to_records(train),
        "incoming": incoming,
        "actual_flags": actual_flags
    }


if __name__ == "__main__":
    data = make_spot_cases(1)

    print("Training cars:", len(data["train"]))
    print("Incoming cars:", len(data["incoming"]))
    print("Anomalies:", sum(data["actual_flags"]))