from itertools import product
from math import fsum

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted change and the closest qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    inputs = ("Clndrs", "Volume", "Model", "origin")
    observed = {name: sorted({row[name] for row in train}) for name in inputs}
    spans = {name: values[-1] - values[0] for name, values in observed.items()}

    def meets(name, value):
        if name.endswith("+"):
            return value >= target[name]
        return value <= target[name]

    def difference(name, value):
        return abs(value - car[name]) / (spans[name] or 1)

    def alternative_key(row):
        distance = fsum(
            allowed_changes.get(name, 1.0) * difference(name, row[name])
            for name in inputs
        )
        return distance, row["car_id"]

    alternative = min(
        (row for row in train if all(meets(name, row[name]) for name in target)),
        key=alternative_key,
        default=None,
    )
    if alternative is not None:
        result["alternative_id"] = int(alternative["car_id"])

    editable = [name for name in inputs if name in allowed_changes and spans[name]]
    if not editable:
        return result

    # Search combinations of observed settings, keeping the original value
    # available for each input so any subset of edits can be considered.
    options = [sorted(set(observed[name]) | {car[name]}) for name in editable]
    costs = [
        {value: allowed_changes[name] * difference(name, value) for value in values}
        for name, values in zip(editable, options)
    ]
    candidates = []
    rankings = []
    for values in product(*options):
        changes = {
            name: value
            for name, value in zip(editable, values)
            if value != car[name]
        }
        if changes:
            cost = fsum(table[value] for table, value in zip(costs, values))
            candidates.append(changes)
            rankings.append((cost, len(changes), values))

    baseline = {name: car[name] for name in inputs}
    remaining = list(range(len(candidates)))
    for name in target:
        # Reuse the MPG predictor for other goals by supplying their values
        # as the regression target.
        training_rows = (
            train if name == "Mpg+" else [{**row, "Mpg+": row[name]} for row in train]
        )
        predictions = guess(
            training_rows, [{**baseline, **candidates[index]} for index in remaining]
        )["mpg"]
        remaining = [
            index
            for index, prediction in zip(remaining, predictions)
            if meets(name, prediction)
        ]
        if not remaining:
            return result

    if remaining:
        result["changes"] = candidates[min(remaining, key=rankings.__getitem__)]
    return result
