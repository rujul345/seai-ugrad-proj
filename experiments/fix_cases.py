from data_utils import load_split, to_records

GOALS = ["Lbs-", "Acc+", "Mpg+"]

TARGET = {
    "Mpg+": 30,
    "Lbs-": 3000
}

ALLOWED_CHANGES = {
    "Clndrs": 1.0,
    "Volume": 1.0,
    "Model": 1.0,
    "origin": 1.0
}


def make_fix_cases(trial):
    train, test = load_split(trial)

    cases = []

    for car in to_records(test):
        # Only test cars that violate at least one requirement
        if car["Mpg+"] >= 30 and car["Lbs-"] <= 3000:
            continue

        cases.append({
            "car": car,
            "target": TARGET.copy(),
            "allowed_changes": ALLOWED_CHANGES.copy()
        })

        if len(cases) == 10:
            break

    return {
        "train": to_records(train),
        "cases": cases
    }


def score_car(car, minimums, maximums):
    values = []

    for feature in GOALS:
        spread = maximums[feature] - minimums[feature]

        if spread == 0:
            value = 0.5
        else:
            value = (
                car[feature] - minimums[feature]
            ) / spread

        if feature == "Lbs-":
            value = 1 - value

        values.append(value)

    return sum(values) / 3


import math


def meets_target(car, target):
    for feature, limit in target.items():
        if feature.endswith("-"):
            if car[feature] > limit:
                return False
        elif car[feature] < limit:
            return False

    return True


def check_fix(data, case, result):
    if not isinstance(result, dict):
        raise ValueError("Fix must return a dictionary")

    changes = result.get("changes")
    alternative_id = result.get("alternative_id")

    if not isinstance(changes, dict):
        raise ValueError("Changes must be a dictionary")

    allowed = case["allowed_changes"]

    train = data["train"]

    # Use training-set ranges for change-cost calculation
    ranges = {}

    for feature in allowed:
        values = [row[feature] for row in train]
        ranges[feature] = max(values) - min(values)

    cost = 0.0

    for feature, value in changes.items():
        if feature not in allowed:
            raise ValueError("Change to a prohibited feature")

        if not isinstance(value, (int, float)):
            raise ValueError("Change must be numeric")

        if not math.isfinite(value):
            raise ValueError("Change must be finite")

        spread = ranges[feature]

        if spread == 0 and value != case["car"][feature]:
            raise ValueError("Cannot change constant feature")

        if spread:
            cost += (
                allowed[feature]
                * abs(value - case["car"][feature])
                / spread
            )

    # Validate replacement against observed training records
    valid_alternative = False

    if alternative_id is not None:
        matches = [
            row for row in train
            if row["car_id"] == alternative_id
        ]

        if not matches:
            raise ValueError("Unknown alternative ID")

        valid_alternative = meets_target(
            matches[0], case["target"]
        )

    return {
        "change_cost": cost,
        "has_changes": bool(changes),
        "alternative_valid": valid_alternative,
        "target_met_by_alternative": int(valid_alternative)
    }