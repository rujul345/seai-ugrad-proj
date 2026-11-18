import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import choose


def test_choose_budget_and_reproducibility():
    auto = pd.read_csv("data/auto93.csv")
    train, test = train_test_split(auto, test_size=0.2, random_state=42)
    best, worst, sample = choose.choose(test, budget=20, seed=1, reference=train)
    assert len(sample) == 20
    assert best["score"] == sample["score"].max()
    assert worst["score"] == sample["score"].min()
    _, _, again = choose.choose(test, budget=20, seed=1, reference=train)
    pd.testing.assert_frame_equal(sample, again)


def test_choose_metrics_and_budget():
    auto = pd.read_csv("data/auto93.csv")
    train, test = train_test_split(auto, test_size=0.2, random_state=42)
    results = choose.evaluate(test, budget=20, reference=train)
    assert results["evaluated"] == 20
    assert 0 <= results["best_percentile"] <= 1
    assert 0 <= results["worst_percentile"] <= 1
    assert results["best_regret"] >= -1e-12
    assert results["worst_regret"] >= -1e-12
    with pytest.raises(ValueError):
        choose.choose(test, budget=0, reference=train)
