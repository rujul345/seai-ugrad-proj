import pandas as pd

# Calculate a score for each car
def rank_cars(auto):

    # Normalize weight so lighter cars get higher scores
    weight = 1 - (auto["Lbs-"] - auto["Lbs-"].min()) / (auto["Lbs-"].max() - auto["Lbs-"].min())

    # Normalize acceleration so higher values get higher scores
    acc = (auto["Acc+"] - auto["Acc+"].min()) / (auto["Acc+"].max() - auto["Acc+"].min())

    # Normalize MPG so higher MPG gets a higher score
    mpg = (auto["Mpg+"] - auto["Mpg+"].min()) / (auto["Mpg+"].max() - auto["Mpg+"].min())

    # Average the three values to calculate the score
    auto["score"] = (weight + acc + mpg) / 3

    return auto


if __name__ == "__main__":

    # Read in the car dataset
    auto = pd.read_csv("data/auto93.csv")

    # Calculate the scores using our function
    auto = rank_cars(auto)

    # Find the best 10 cars
    best = auto.sort_values("score", ascending=False)
    print("Best 10 cars:")
    print(best.head(10))

    # Find the worst 10 cars
    worst = auto.sort_values("score", ascending=True)
    print("\nWorst 10 cars:")
    print(worst.head(10))