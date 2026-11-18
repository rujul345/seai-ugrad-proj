import pandas as pd
from core import score_cars

if __name__ == "__main__":
    # Read the cars dataset
    auto = pd.read_csv("data/auto93.csv")

    # Calculate scores using core.py
    auto = score_cars(auto)

    # Find the best 10 cars
    best = auto.sort_values("score", ascending=False)
    print("Best 10 cars:")
    print(best.head(10))

    # Find the worst 10 cars
    worst = auto.sort_values("score", ascending=True)
    print("\nWorst 10 cars:")
    print(worst.head(10))
    # Check that all scores are between 0 and 1
    assert auto["score"].between(0, 1).all()

    # Check that all 398 cars are still present
    assert len(auto) == 398

    print("All checks passed!")