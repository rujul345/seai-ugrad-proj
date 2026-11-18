import sys
sys.path.insert(0, "src") # For importing justify

import pandas as pd
import core
from justify import verdict, wrong_for_buyer, why


def test_verdict_best_and_worst():
    auto = pd.read_csv("data/auto93.csv")
    scores = core.score_cars(auto)["score"]

    # The best-scoring car is a good buy, the worst is a bad buy
    assert verdict(auto, scores.idxmax())[0] == "good buy"
    assert verdict(auto, scores.idxmin())[0] == "bad buy"


def test_wrong_for_buyer_names_failed_requirements():
    auto = pd.read_csv("data/auto93.csv")

    # The first car is a 10 MPG V8, so it fails the MPG requirement
    lines = wrong_for_buyer(auto.iloc[0])
    assert any(line.startswith("Mpg+") for line in lines)


def test_why_thirsty_car_blames_big_engine():
    auto = pd.read_csv("data/auto93.csv")

    # The first car should be called thirsty because of its big engine
    reasons = why(auto, auto.iloc[0])
    thirsty = [line for line in reasons if line.startswith("thirsty")]
    assert thirsty and "bigger engines" in thirsty[0]


def test_best_car_has_nothing_to_blame():
    auto = pd.read_csv("data/auto93.csv")
    best = auto.iloc[core.score_cars(auto)["score"].idxmax()]

    # The best car meets every requirement, so there is nothing to explain away
    assert wrong_for_buyer(best) == []
    assert why(auto, best) == []
