from itertools import combinations

import ezr
from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted fix and the closest measured alternative."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")

    def reaches(goal, value):
        threshold = target[goal]
        return value <= threshold if goal.endswith("-") else value >= threshold

    table = ezr.Tbl([
        list(features),
        *([row[name] for name in features] for row in train),
    ])
    original = [car[name] for name in features]
    alternatives = (
        (ezr.xdist(table, original, values), row["car_id"])
        for row, values in zip(train, table.rows)
        if all(reaches(goal, row[goal]) for goal in target)
    )
    nearest = min(alternatives, default=None)
    if nearest is not None:
        result["alternative_id"] = nearest[1]

    # The neighbor predictor averages observed outcomes with positive weights.
    for goal in target:
        if not any(reaches(goal, row[goal]) for row in train):
            return result

    editable = [name for name in features if name in allowed_changes]
    costs = {}
    for name in editable:
        values = {row[name] for row in train}
        span = max(values) - min(values)
        costs[name] = {
            value: allowed_changes[name] * (
                abs(value - car[name]) / span if span else 1.0
            )
            for value in values
            if value != car[name]
        }

    # Try complete donor configurations and their partial substitutions.
    candidates = set()
    for row in train:
        edits = tuple(
            (name, row[name]) for name in editable if row[name] != car[name]
        )
        for count in range(1, len(edits) + 1):
            candidates.update(combinations(edits, count))

    ordered = sorted(
        candidates,
        key=lambda edits: (
            sum(costs[name][value] for name, value in edits),
            len(edits),
            edits,
        ),
    )

    # Use the same neighborhood for every goal by changing only the label.
    examples = {
        goal: train if goal == "Mpg+" else [
            {**row, "Mpg+": row[goal]} for row in train
        ]
        for goal in target
    }
    for start in range(0, len(ordered), 32):
        batch = ordered[start:start + 32]
        surviving = [(edits, {**car, **dict(edits)}) for edits in batch]
        for goal in target:
            predictions = guess(examples[goal], [
                query for _, query in surviving
            ])["mpg"]
            surviving = [
                candidate
                for candidate, value in zip(surviving, predictions)
                if reaches(goal, value)
            ]
            if not surviving:
                break
        if surviving:
            result["changes"] = dict(surviving[0][0])
            break

    return result
