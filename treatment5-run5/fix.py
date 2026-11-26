from itertools import combinations
from statistics import fmean

import ezr


def fix(train, car, target, allowed_changes):
    """Find a low-cost counterfactual and a nearby car with measured results."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")
    goals = tuple(target)

    def meets(values):
        return all(
            value <= target[goal] if goal.endswith("-") else value >= target[goal]
            for goal, value in zip(goals, values)
        )

    original = tuple(car[name] for name in features)
    profiles = [tuple(example[name] for name in features) for example in train]
    outcomes = [tuple(example[goal] for goal in goals) for example in train]
    qualifying = [
        index for index, values in enumerate(outcomes) if meets(values)
    ]
    if not qualifying:
        return result

    table = ezr.Tbl([features, *profiles])
    closest = min(
        qualifying,
        key=lambda index: (
            ezr.xdist(table, original, profiles[index]),
            train[index]["car_id"],
        ),
    )
    result["alternative_id"] = train[closest]["car_id"]

    editable = [index for index, name in enumerate(features) if name in allowed_changes]
    spans = {
        index: max(row[index] for row in profiles) - min(row[index] for row in profiles)
        for index in editable
    }
    editable = [index for index in editable if spans[index] > 0]
    if not editable:
        return result

    # Try every subset of the edits needed to match a qualifying car's profile.
    candidates = {}
    for index in qualifying:
        donor = profiles[index]
        differing = [position for position in editable if donor[position] != original[position]]
        for count in range(1, len(differing) + 1):
            for positions in combinations(differing, count):
                row = list(original)
                cost = 0.0
                for position in positions:
                    row[position] = donor[position]
                    cost += allowed_changes[features[position]] * (
                        abs(donor[position] - original[position]) / spans[position]
                    )
                candidates[tuple(row)] = (cost, count)

    measured = {}
    for profile, values in zip(profiles, outcomes):
        measured.setdefault(profile, []).append(values)

    # Reuse each feature's distance to the training rows across candidates.
    squared_gaps = {}

    def predicts_match(profile):
        if profile in measured:
            return meets(tuple(fmean(values) for values in zip(*measured[profile])))

        columns = []
        for col, value in zip(table.x, profile):
            key = (col.at, value)
            if key not in squared_gaps:
                squared_gaps[key] = [
                    ezr.gap(col, value, row[col.at]) ** 2 for row in profiles
                ]
            columns.append(squared_gaps[key])

        neighbors = sorted(
            (sum(gaps) / len(features), values)
            for gaps, values in zip(zip(*columns), outcomes)
        )
        cutoff = neighbors[min(7, len(neighbors) - 1)][0]
        weighted = [0.0] * len(goals)
        total_weight = 0.0
        for distance, values in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (0.01 + distance)
            total_weight += weight
            for index, value in enumerate(values):
                weighted[index] += weight * value
        return meets(tuple(value / total_weight for value in weighted))

    for profile in sorted(candidates, key=lambda row: (candidates[row], row)):
        if predicts_match(profile):
            result["changes"] = {
                name: new
                for name, old, new in zip(features, original, profile)
                if new != old
            }
            break

    return result
