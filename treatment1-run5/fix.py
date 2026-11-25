from itertools import combinations


def fix(train, car, target, allowed_changes):
    """Find a low-cost change and the closest car that meets the target."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    columns = ("Clndrs", "Volume", "Model", "origin")

    def meets_target(row):
        return all(
            row[goal] <= threshold if goal.endswith("-")
            else row[goal] >= threshold
            for goal, threshold in target.items()
        )

    def profile(row):
        return tuple(row[column] for column in columns)

    original = profile(car)
    observations = [(profile(row), meets_target(row), row["car_id"]) for row in train]
    successful = [(values, car_id) for values, meets, car_id in observations if meets]
    if not successful:
        return result

    spans = tuple(
        max(values[index] for values, _, _ in observations)
        - min(values[index] for values, _, _ in observations)
        for index in range(len(columns))
    )

    def distance(left, right):
        # Origin is categorical when comparing cars.
        total = float(left[3] != right[3])
        for index in range(3):
            difference = abs(left[index] - right[index])
            span = spans[index]
            total += difference / span if span else float(difference != 0)
        return total

    result["alternative_id"] = min(
        successful, key=lambda item: (distance(original, item[0]), item[1])
    )[1]

    # Try copying any subset of the permitted differences from a car
    # that meets the target. Each replacement value is observed in train.
    permitted = [index for index, column in enumerate(columns) if column in allowed_changes]
    candidates = {}
    for values, _ in successful:
        different = [index for index in permitted if values[index] != original[index]]
        for size in range(1, len(different) + 1):
            for changed in combinations(different, size):
                candidate = list(original)
                cost = 0.0
                for index in changed:
                    candidate[index] = values[index]
                    difference = abs(values[index] - original[index])
                    span = spans[index]
                    # A constant column can only be changed to its sole
                    # observed value. Charge one unit of its weight.
                    cost += allowed_changes[columns[index]] * (
                        difference / span if span else 1.0
                    )
                candidates[tuple(candidate)] = (cost, size)

    # Count each measured outcome once, including the original car.
    examples = [(values, meets) for values, meets, _ in observations]
    if all(car_id != car["car_id"] for _, _, car_id in observations):
        examples.append((original, meets_target(car)))

    for candidate in sorted(candidates, key=lambda values: (candidates[values], values)):
        # Require a majority among the closest examples to meet all goals
        # together. Exact feature matches take precedence over nearby cars.
        closest = float("inf")
        votes = 0
        for values, meets in examples:
            gap = distance(candidate, values)
            if gap < closest - 1e-12:
                closest = gap
                votes = 0
            if abs(gap - closest) <= 1e-12:
                votes += 1 if meets else -1
        if votes > 0:
            result["changes"] = {
                column: value
                for column, value, old in zip(columns, candidate, original)
                if value != old
            }
            break

    return result
