import sys
sys.path.insert(0, "src") # For importing certify

import pandas as pd
from certify import compare_groups


def test_meaningful_difference():
    # Newer cars perform better than older cars
    auto = pd.DataFrame({
        "Model": [70, 71, 72, 73, 80, 81, 82, 83],
        "Lbs-": [4000, 3900, 4100, 3800, 2000, 2100, 1900, 2200],
        "Acc+": [9, 10, 8, 11, 17, 16, 18, 15],
        "Mpg+": [12, 14, 11, 15, 35, 33, 37, 32]
    })

    difference = compare_groups(auto)

    if difference > 0.05:
        print("Test 1 PASSED: Newer cars are better")
    else:
        print("Test 1 FAILED")


def test_no_meaningful_difference():
    # Older and newer cars have identical performance
    auto = pd.DataFrame({
        "Model": [70, 71, 72, 73, 80, 81, 82, 83],
        "Lbs-": [2000, 2100, 1900, 2200, 2000, 2100, 1900, 2200],
        "Acc+": [15, 16, 14, 17, 15, 16, 14, 17],
        "Mpg+": [30, 32, 28, 34, 30, 32, 28, 34]
    })

    difference = compare_groups(auto)

    if abs(difference) < 0.05:
        print("Test 2 PASSED: No meaningful difference")
    else:
        print("Test 2 FAILED")


def test_older_cars_better():
    # Older cars perform better than newer cars
    auto = pd.DataFrame({
        "Model": [70, 71, 72, 73, 80, 81, 82, 83],
        "Lbs-": [2000, 2100, 1900, 2200, 4000, 3900, 4100, 3800],
        "Acc+": [17, 16, 18, 15, 9, 10, 8, 11],
        "Mpg+": [35, 33, 37, 32, 12, 14, 11, 15]
    })

    difference = compare_groups(auto)

    if difference < -0.05:
        print("Test 3 PASSED: Older cars are better")
    else:
        print("Test 3 FAILED")


if __name__ == "__main__":
    test_meaningful_difference()
    test_no_meaningful_difference()
    test_older_cars_better()
