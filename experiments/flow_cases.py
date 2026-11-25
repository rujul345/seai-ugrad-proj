from data_utils import load_split, to_records


def make_flow_cases(trial):
    train, test = load_split(trial)

    # Actual MPG stays inside the evaluator
    actual_mpg = test["Mpg+"].tolist()

    # Hide MPG from the incoming cars
    incoming = to_records(
        test.drop(columns=["Mpg+"])
    )

    return {
        "train": to_records(train),
        "incoming": incoming,
        "actual_mpg": actual_mpg
    }


if __name__ == "__main__":
    cases = make_flow_cases(1)

    print("Training cars:", len(cases["train"]))
    print("Incoming cars:", len(cases["incoming"]))
    print("Actual MPG values:", len(cases["actual_mpg"]))
    print("MPG hidden:", "Mpg+" not in cases["incoming"][0])