
import core
import pandas as pd


def compare_groups(auto):
    # Calculate scores for all cars
    auto = core.score_cars(auto)

    # Divide cars into older and newer groups
    median_year = auto["Model"].median()

    older = auto[auto["Model"] <= median_year]
    newer = auto[auto["Model"] > median_year]

    # Calculate average scores
    older_avg = older["score"].mean()
    newer_avg = newer["score"].mean()

    # Calculate the difference
    difference = newer_avg - older_avg

    # Define what counts as a meaningful difference
    threshold = 0.05

    print("Older cars average:", round(older_avg, 3))
    print("Newer cars average:", round(newer_avg, 3))
    print("Difference:", round(difference, 3))

    if difference > threshold:
        print("Newer cars are meaningfully better.")
    elif difference < -threshold:
        print("Older cars are meaningfully better.")
    else:
        print("No meaningful difference.")

    return difference


def main():
    auto = pd.read_csv("data/auto93.csv")
    compare_groups(auto)


if __name__ == "__main__":
    main()
