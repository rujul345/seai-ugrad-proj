# Test unusual car detection and suspicious MPG claims

import sys
from pathlib import Path

import pandas as pd
import pytest

# Import the project source files when tests run from the repository root
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spot import unusual_cars, suspicious_mpg


def sample_cars():
    # Make a small predictable training set with different car attributes
    return pd.DataFrame({
        "Clndrs": [4, 4, 6, 6, 8, 8, 4, 6, 8, 4, 6, 8],
        "Volume": [90, 110, 160, 190, 250, 300, 100, 180, 280, 120, 200, 260],
        "Model": [70, 72, 74, 76, 78, 80, 71, 75, 79, 73, 77, 81],
        "Lbs-": [1900, 2100, 2600, 2900, 3500, 3900, 2000, 2750, 3700, 2200, 3000, 3600],
        "Acc+": [14, 15, 16, 17, 18, 19, 15, 16, 18, 15, 17, 18],
        "Mpg+": [35, 33, 28, 25, 20, 17, 34, 27, 19, 32, 24, 18],
    })


def test_unusual_cars_detects_extreme_record():
    # A car with an extreme weight should be flagged as unusual
    train = sample_cars()
    # Copy one normal car so we can change it without changing training data
    test = train.iloc[[0]].copy()
    test.loc[test.index[0], "Lbs-"] = 20000
    # Check the modified car against the unchanged training reference
    result = unusual_cars(train, test)
    # The extreme car should be flagged, and no extra rows added
    assert bool(result["unusual"].iloc[0])
    assert len(result) == 1


def test_unusual_cars_keeps_normal_record():
    # An ordinary training-like car should not be flagged
    train = sample_cars()
    # Check an unchanged example from the same data distribution
    result = unusual_cars(train, train.iloc[[0]])
    assert not bool(result["unusual"].iloc[0])


def test_suspicious_mpg_detects_false_claim():
    # A very large reported MPG should disagree with the trained prediction
    train = sample_cars()
    # Copy one normal car so we can change it without changing training data
    test = train.iloc[[0]].copy()
    test.loc[test.index[0], "Mpg+"] = 200
    # The MPG model is trained on the original values, not the fake claim
    result = suspicious_mpg(train, test)
    assert bool(result["suspicious_mpg"].iloc[0])
    # The reported MPG should differ from the prediction by over 100
    assert result["mpg_error"].iloc[0] > 100


def test_suspicious_mpg_keeps_normal_claim():
    # An ordinary MPG value should not be considered suspicious
    train = sample_cars()
    # The original MPG should be close enough to the model prediction
    result = suspicious_mpg(train, train.iloc[[0]])
    assert not bool(result["suspicious_mpg"].iloc[0])


@pytest.mark.parametrize("detector", [unusual_cars, suspicious_mpg])
def test_invalid_cutoff(detector):
    # Cutoffs must be valid percentiles
    train = sample_cars()
    with pytest.raises(ValueError):
        detector(train, train, cutoff=1)
