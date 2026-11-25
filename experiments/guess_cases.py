from data_utils import load_split, to_records


def make_guess_cases(trial):
    train, test = load_split(trial)

    return {
        "train": to_records(train),
        "test": to_records(test.drop(columns=["Mpg+"])),
        "actual_mpg": test["Mpg+"].tolist()
    }


if __name__ == "__main__":
    data = make_guess_cases(1)

    print("Training cars:", len(data["train"]))
    print("Test cars:", len(data["test"]))
    print("Actual MPG values:", len(data["actual_mpg"]))
    print("MPG hidden:", "Mpg+" not in data["test"][0])