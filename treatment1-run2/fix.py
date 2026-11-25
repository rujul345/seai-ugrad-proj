from itertools import product


def fix(train, car, target, allowed_changes):
    """Find a low-cost feature change and a similar qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train or not target:
        return result

    names = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[name] for name in names)

    def meets_target(row):
        return all(
            row[goal] >= threshold if goal.endswith("+") else row[goal] <= threshold
            for goal, threshold in target.items()
        )

    profiles = [
        (tuple(row[name] for name in names), meets_target(row), row["car_id"])
        for row in train
    ]
    qualifying = [
        (values, car_id) for values, meets, car_id in profiles if meets
    ]
    if not qualifying:
        return result

    spans = []
    for column in zip(*(values for values, _, _ in profiles)):
        # A constant column still has a defined distance for an out-of-range car.
        spans.append(max(column) - min(column) or 1)

    def distance(left, right):
        return sum(
            abs(a - b) / span for a, b, span in zip(left, right, spans)
        )

    result["alternative_id"] = min(
        qualifying,
        key=lambda item: (distance(original, item[0]), item[1]),
    )[1]

    # Try applying every subset of the allowed edits from each qualifying car.
    candidates = set()
    for values, _ in qualifying:
        options = [
            (old, new) if name in allowed_changes and old != new else (old,)
            for name, old, new in zip(names, original, values)
        ]
        candidates.update(product(*options))
    candidates.discard(original)

    def change_rank(values):
        deltas = [
            allowed_changes[name] * (abs(new - old) / span)
            for name, old, new, span in zip(names, original, values, spans)
            if old != new
        ]
        return sum(deltas), len(deltas), values

    qualifying_profiles = {values for values, _ in qualifying}
    failing_profiles = {values for values, meets, _ in profiles if not meets}
    for values in sorted(candidates, key=change_rank):
        if values not in qualifying_profiles:
            # For an unobserved combination, require its nearest qualifying
            # example to be closer than every example that misses the target.
            nearest_success = min(
                distance(values, peer) for peer in qualifying_profiles
            )
            if any(
                distance(values, peer) <= nearest_success
                for peer in failing_profiles
            ):
                continue

        result["changes"] = {
            name: new
            for name, old, new in zip(names, original, values)
            if old != new
        }
        break

    return result
