from heapq import nsmallest
from math import exp, fsum, log


def fix(train, car, target, allowed_changes):
    """Find a low-cost feature change and a similar qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    columns = ("Clndrs", "Volume", "Model", "origin")

    def meets_target(row):
        return all(
            row[column] >= threshold if column.endswith("+")
            else row[column] <= threshold
            for column, threshold in target.items()
        )

    qualifying = [row for row in train if meets_target(row)]
    if not qualifying:
        return result

    original = tuple(car[column] for column in columns)
    bounds = [
        (min(row[column] for row in train), max(row[column] for row in train))
        for column in columns
    ]

    def feature_cost(index, value):
        low, high = bounds[index]
        return (
            allowed_changes.get(columns[index], 1.0)
            * abs(value - original[index]) / (high - low)
            if high > low else 0.0
        )

    def alternative_key(row):
        distance = fsum(
            feature_cost(index, row[column])
            for index, column in enumerate(columns)
        )
        return distance, row["car_id"]

    result["alternative_id"] = min(qualifying, key=alternative_key)["car_id"]

    editable = [
        index for index, column in enumerate(columns)
        if column in allowed_changes
    ]
    if not editable:
        return result

    # Try subsets of each qualifying car's feature differences.
    candidates = set()
    for row in qualifying:
        proposals = [original]
        for index in editable:
            value = row[columns[index]]
            if value != original[index]:
                proposals += [
                    proposal[:index] + (value,) + proposal[index + 1:]
                    for proposal in proposals
                ]
        candidates.update(proposals[1:])

    def candidate_key(values):
        return (
            fsum(feature_cost(index, values[index]) for index in editable),
            sum(values[index] != original[index] for index in editable),
            values,
        )

    def model_inputs(values):
        cylinders, volume, year, origin = values
        return cylinders / 2.0, log(volume) / 0.20, year / 2.5, origin

    # Estimate joint success using the same feature scales as the MPG model.
    # Include the original car's measured outcome if it is outside train.
    known = [
        (model_inputs(tuple(row[column] for column in columns)), meets_target(row))
        for row in train
    ]
    if all(row["car_id"] != car["car_id"] for row in train):
        known.append((model_inputs(original), meets_target(car)))

    def predicts_success(values):
        cylinders, volume, year, origin = model_inputs(values)
        neighbors = [
            (
                (cylinders - other_cylinders) ** 2
                + (volume - other_volume) ** 2
                + (year - other_year) ** 2
                + 0.75 * (origin != other_origin),
                meets,
            )
            for (other_cylinders, other_volume, other_year, other_origin), meets
            in known
        ]
        exact = [meets for distance, meets in neighbors if distance == 0.0]
        if exact:
            return 2 * sum(exact) > len(exact)

        nearest = nsmallest(12, neighbors)
        minimum = nearest[0][0]
        cutoff = nearest[-1][0]
        bandwidth = max(1.0, cutoff - minimum)
        vote = fsum(
            exp(-2.0 * (distance - minimum) / bandwidth)
            * (1 if meets else -1)
            for distance, meets in neighbors
            if distance <= cutoff
        )
        return vote > 0.0

    for values in sorted(candidates, key=candidate_key):
        if predicts_success(values):
            result["changes"] = {
                columns[index]: values[index]
                for index in editable
                if values[index] != original[index]
            }
            break

    return result
