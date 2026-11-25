from data_utils import load_split, to_records


def make_remember_cases(trial):
    train, test = load_split(trial)

    # Calculate scores independently of src/core.py
    scored = train.copy().reset_index(drop=True)

    weight = 1 - (
        (scored["Lbs-"] - scored["Lbs-"].min())
        / (scored["Lbs-"].max() - scored["Lbs-"].min())
    )

    acc = (
        (scored["Acc+"] - scored["Acc+"].min())
        / (scored["Acc+"].max() - scored["Acc+"].min())
    )

    mpg = (
        (scored["Mpg+"] - scored["Mpg+"].min())
        / (scored["Mpg+"].max() - scored["Mpg+"].min())
    )

    scored["reference_score"] = (weight + acc + mpg) / 3

    # Stable tie-breaking by car ID
    scored = scored.sort_values(
        ["reference_score", "car_id"],
        ascending=[False, True]
    )

    best_ids = scored.head(10)["car_id"].tolist()

    worst_ids = scored.sort_values(
        ["reference_score", "car_id"],
        ascending=[True, True]
    ).head(10)["car_id"].tolist()

    return {
        "train": to_records(train),
        "true_best": best_ids,
        "true_worst": worst_ids
    }


if __name__ == "__main__":
    data = make_remember_cases(1)

    print("Training cars:", len(data["train"]))
    print("Reference best:", data["true_best"])
    print("Reference worst:", data["true_worst"])