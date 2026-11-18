import pandas as pd

# Normalize a column between 0 and 1
def normalize(column):
    return (column - column.min()) / (column.max() - column.min())

# Calculate a score for every car
def score_cars(auto):
    weight = 1 - normalize(auto["Lbs-"])
    acc = normalize(auto["Acc+"])
    mpg = normalize(auto["Mpg+"])

    auto = auto.copy()
    auto["score"] = (weight + acc + mpg) / 3

    return auto

# Read the dataset
if __name__ == "__main__":
    auto = pd.read_csv("data/auto93.csv")
    print(auto.head())