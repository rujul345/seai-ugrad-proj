from itertools import islice, product
from math import fsum

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted repair and the closest qualifying car."""
    if not train:
        return {"changes": {}, "alternative_id": None}

    features = ("Clndrs", "Volume", "Model", "origin")
    observed = tuple(car[column] for column in features)
    rows = [tuple(row[column] for column in features) for row in train]
    domains = [sorted(set(values)) for values in zip(*rows)]
    spans = [values[-1] - values[0] for values in domains]

    def meets(value, goal):
        threshold = target[goal]
        return value >= threshold if goal.endswith("+") else value <= threshold

    def difference(index, value):
        gap = abs(value - observed[index])
        span = spans[index]
        return gap / span if span else float(gap != 0)

    def similarity(index):
        profile = rows[index]
        return (
            fsum(
                (float(value != observed[i]) if column == "origin"
                 else difference(i, value))
                for i, (column, value) in enumerate(zip(features, profile))
            ),
            train[index]["car_id"],
        )

    qualifying = (
        index for index, row in enumerate(train)
        if all(meets(row[goal], goal) for goal in target)
    )
    alternative = min(qualifying, key=similarity, default=None)
    result = {
        "changes": {},
        "alternative_id": (
            train[alternative]["car_id"] if alternative is not None else None
        ),
    }

    editable = [i for i, column in enumerate(features) if column in allowed_changes]
    if not editable:
        return result

    # Search observed values while allowing unedited features to stay fixed.
    options = []
    costs = []
    for i, column in enumerate(features):
        values = set(domains[i]) if i in editable else set()
        values.add(observed[i])
        options.append(sorted(values))
        weight = allowed_changes.get(column, 0)
        costs.append({value: weight * difference(i, value) for value in values})

    def repair_order(profile):
        return (
            fsum(cost[value] for cost, value in zip(costs, profile)),
            sum(old != new for old, new in zip(observed, profile)),
            profile,
        )

    candidates = sorted(
        (profile for profile in product(*options) if profile != observed),
        key=repair_order,
    )

    # Use measured goal averages for exact feature matches and the existing
    # neighbor model for feature combinations absent from the training data.
    matches = {}
    for profile, row in zip(rows, train):
        matches.setdefault(profile, []).append(row)

    training_by_goal = {
        goal: train if goal == "Mpg+" else [
            {**row, "Mpg+": row[goal]} for row in train
        ]
        for goal in target
    }

    remaining = iter(candidates)
    while batch := list(islice(remaining, 32)):
        viable = batch
        for goal in target:
            unseen = [profile for profile in viable if profile not in matches]
            estimates = {}
            if unseen:
                test = [dict(zip(features, profile)) for profile in unseen]
                estimates.update(zip(
                    unseen, guess(training_by_goal[goal], test)["mpg"]
                ))
            for profile in viable:
                if profile in matches:
                    examples = matches[profile]
                    estimates[profile] = (
                        fsum(row[goal] for row in examples) / len(examples)
                    )
            viable = [
                profile for profile in viable if meets(estimates[profile], goal)
            ]
            if not viable:
                break

        if viable:
            result["changes"] = {
                column: new
                for column, old, new in zip(features, observed, viable[0])
                if new != old
            }
            break

    return result
