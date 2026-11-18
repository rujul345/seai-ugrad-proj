import sys
sys.path.insert(0, "src") # For importing flow

import pandas as pd
from flow import arrival_order, failed_requirements, decide, flow, certify_bought


def test_arrival_order_keeps_every_car():
    auto = pd.read_csv("data/auto93.csv")
    stream = arrival_order(auto)

    # Shuffling should not add or lose any cars
    assert len(stream) == len(auto)

    # The order should change, since the csv is sorted by MPG
    assert not stream["Mpg+"].is_monotonic_increasing


def test_failed_requirements():
    good = pd.Series({"Mpg+": 40, "Lbs-": 2000, "Acc+": 18})
    bad = pd.Series({"Mpg+": 10, "Lbs-": 4500, "Acc+": 18})

    # A light, efficient car passes every requirement
    assert failed_requirements(good) == []

    # A heavy, thirsty car fails on MPG and weight
    assert failed_requirements(bad) == ["Mpg+", "Lbs-"]


def test_decide_waits_during_warmup():
    auto = pd.read_csv("data/auto93.csv")

    # Nothing is bought before the warmup is over
    assert decide(auto.head(5), warmup=20) == "watch"


def test_flow_never_buys_a_failing_car():
    auto = pd.read_csv("data/auto93.csv")
    stream = flow(auto)

    # Every car gets a decision
    assert len(stream) == len(auto)
    assert stream["decision"].isin(["watch", "buy", "pass", "reject"]).all()

    # No bought car breaks the buyer's requirements
    bought = stream[stream["decision"] == "buy"]
    for _, car in bought.iterrows():
        assert failed_requirements(car) == []


def test_bought_cars_are_meaningfully_better():
    auto = pd.read_csv("data/auto93.csv")
    stream = flow(auto)

    # Fewer than half the cars are bought, so certify's median split works
    assert (stream["decision"] == "buy").mean() < 0.5

    # certify should say the cars bought on the spot beat the rest
    # (0.05 is the meaningful-difference threshold used in certify.py)
    assert certify_bought(stream) > 0.05
