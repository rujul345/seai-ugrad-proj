import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Load the dataset and add car IDs
def load_data():
    auto = pd.read_csv(ROOT / "data" / "auto93.csv", na_values=["?"])
    auto["car_id"] = range(len(auto))
    return auto


# Load one of our saved train/test splits
def load_split(trial):
    auto = load_data()

    train_ids = pd.read_csv(
        ROOT / "experiments" / "splits" /
        f"trial{trial:02d}_train.csv"
    )["car_id"]

    test_ids = pd.read_csv(
        ROOT / "experiments" / "splits" /
        f"trial{trial:02d}_test.csv"
    )["car_id"]

    # Match the saved split IDs in their saved order
    auto = auto.set_index("car_id", drop=False)

    train = auto.loc[train_ids].copy()
    test = auto.loc[test_ids].copy()

    assert len(train) == 318
    assert len(test) == 80

    assert set(train["car_id"]).isdisjoint(set(test["car_id"]))

    return train, test


# Convert a DataFrame into plain Python records
def to_records(data):
    records = data.to_dict(orient="records")

    # Replace pandas missing values with standard Python None
    for car in records:
        for key, value in car.items():
            if pd.isna(value):
                car[key] = None

    return records