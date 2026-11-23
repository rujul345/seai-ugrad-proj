import sys
from pathlib import Path

import pandas as pd
import pytest

# Import Fix and Flow from the project's src folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fix
import flow


# Make a small set of cars with known suitable and unsuitable examples
@pytest.fixture
def cars():
    return pd.DataFrame([
        {"Mpg+": 20, "Lbs-": 3500, "Acc+": 12},  # fails all requirements
        {"Mpg+": 30, "Lbs-": 3000, "Acc+": 15},  # meets requirements, nearby
        {"Mpg+": 40, "Lbs-": 2000, "Acc+": 20},  # meets requirements, farther away
        {"Mpg+": 15, "Lbs-": 4000, "Acc+": 10},  # fails all requirements
    ])


# Check that the suggested changes make an unsuitable car meet every requirement
def test_changes_meet_all_requirements(cars):
    car = cars.iloc[0]
    changes = fix.fix_changes(car, cars)
    assert {x["attribute"] for x in changes} == set(flow.REQUIREMENTS)

    # Apply the proposed targets and confirm none of the buyer's requirements fail
    changed = car.copy()
    for item in changes:
        changed[item["attribute"]] = item["target"]
        assert item["relative_change"] >= 0
    assert flow.failed_requirements(changed) == []


# A car that already meets the requirements should not need changes
def test_suitable_car_needs_no_changes(cars):
    assert fix.fix_changes(cars.iloc[1], cars) == []


# Choose the closest available car that meets all buyer requirements
def test_alternative_is_eligible_and_closest(cars):
    alternative = fix.find_alternative(cars.iloc[0], cars, cars)
    assert alternative.name == 1
    assert flow.failed_requirements(alternative) == []


# Return no alternative when none of the available cars qualify
def test_no_eligible_alternative(cars):
    assert fix.find_alternative(cars.iloc[0], cars.iloc[[0, 3]], cars) is None


# Reject a reference column with no range for normalizing changes
def test_constant_reference_range_rejected(cars):
    reference = cars.copy()
    reference["Mpg+"] = 20
    with pytest.raises(ValueError, match="reference range"):
        fix.fix_changes(cars.iloc[0], reference)
