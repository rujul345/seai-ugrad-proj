import sys
sys.path.insert(0, "src") # For importing blame

import pandas as pd
from blame import BUILD, split_on_goal, fact_gap, blame, reasons


def test_split_on_goal():
    auto = pd.read_csv("data/auto93.csv")
    thirsty, efficient = split_on_goal(auto, "Mpg+")

    # Every car lands in exactly one group
    assert len(thirsty) + len(efficient) == len(auto)

    # Thirsty cars miss the 30 MPG line from flow.py; efficient cars meet it
    assert (thirsty["Mpg+"] < 30).all()
    assert (efficient["Mpg+"] >= 30).all()


def test_thirsty_cars_have_bigger_engines():
    auto = pd.read_csv("data/auto93.csv")
    thirsty, efficient = split_on_goal(auto, "Mpg+")

    # Bigger engines should show up more in the thirsty cars
    assert fact_gap(auto, thirsty, efficient, "Volume") > 0


def test_blame_ranks_every_build_fact():
    auto = pd.read_csv("data/auto93.csv")
    table = blame(auto, "thirsty")

    # Every build fact is ranked once
    assert sorted(table["fact"]) == sorted(BUILD)

    # Biggest gap comes first
    assert table["size"].is_monotonic_decreasing


def test_reasons_for_thirsty_and_efficient_cars():
    auto = pd.read_csv("data/auto93.csv")
    bad_reasons, good_reasons = reasons(blame(auto, "thirsty"))

    # Thirsty cars are blamed on big engines; efficient cars get the opposite
    assert "bigger engines" in bad_reasons
    assert "smaller engines" in good_reasons
