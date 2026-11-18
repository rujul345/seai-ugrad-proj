import sys
sys.path.append("src")

import pandas as pd
from core import score_cars

def test_remember():
    # Read in the dataset
    auto = pd.read_csv("data/auto93.csv")

    # Calculate scores using core.py
    result = score_cars(auto)

    # Check that the score column exists
    assert "score" in result.columns

    # Check that all scores are between 0 and 1
    assert result["score"].between(0, 1).all()

    # Check that all 398 cars are still there
    assert len(result) == 398

    # Check that the best car has the highest score
    best = result.sort_values("score", ascending=False)
    assert best.iloc[0]["score"] == result["score"].max()

    # Check that the worst car has the lowest score
    worst = result.sort_values("score", ascending=True)
    assert worst.iloc[0]["score"] == result["score"].min()