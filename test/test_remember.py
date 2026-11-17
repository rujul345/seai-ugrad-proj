import sys
sys.path.append("src")

import pandas as pd
from remember import rank_cars

def test_rank_cars():
    auto = pd.read_csv("data/auto93.csv")

    result = rank_cars(auto)

    # Check that a score was added
    assert "score" in result.columns

    # Check that every score is between 0 and 1
    assert result["score"].between(0, 1).all()

    # Check that all 398 cars are still present
    assert len(result) == 398