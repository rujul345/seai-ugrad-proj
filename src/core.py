import pandas as pd

# Normalize a column between 0 and 1
def normalize(column):
    return (column - column.min()) / (column.max() - column.min())

# Calculate a score for every car
def score_cars(auto, reference=None):
    # Use training ranges for unseen cars; preserve old behavior by default.
    if reference is None:
        reference = auto

    def scaled(column):
        low = reference[column].min()
        high = reference[column].max()
        if high == low:
            return pd.Series(0.5, index=auto.index)
        return (auto[column] - low) / (high - low)

    weight = 1 - scaled("Lbs-")
    acc = scaled("Acc+")
    mpg = scaled("Mpg+")

    auto = auto.copy()
    auto["score"] = (weight + acc + mpg) / 3

    return auto

# Read the dataset
if __name__ == "__main__":
    auto = pd.read_csv("data/auto93.csv")
    print(auto.head())