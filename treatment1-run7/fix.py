def fix(train, car, target, allowed_changes):
    """Find a low-cost feature change and the closest qualifying car."""
    columns = ("Clndrs", "Volume", "Model", "origin")
    if not train:
        return {"changes": {}, "alternative_id": None}

    def meets_target(row):
        return all(
            row[name] >= threshold if name.endswith("+")
            else row[name] <= threshold
            for name, threshold in target.items()
        )

    qualifying = []
    other_points = set()
    for row in train:
        point = tuple(row[name] for name in columns)
        if meets_target(row):
            qualifying.append((row["car_id"], point))
        else:
            other_points.add(point)

    if not qualifying:
        return {"changes": {}, "alternative_id": None}

    original = tuple(car[name] for name in columns)
    other_points.add(original)
    spans = tuple(
        max(row[name] for row in train) - min(row[name] for row in train)
        for name in columns
    )

    def difference(index, left, right):
        if left == right:
            return 0.0
        span = spans[index]
        return abs(left - right) / span if span else 1.0

    def alternative_key(entry):
        car_id, point = entry
        differences = [
            difference(i, old, new)
            for i, (old, new) in enumerate(zip(original, point))
        ]
        return (
            sum(
                allowed_changes.get(name, 1.0) * delta
                for name, delta in zip(columns, differences)
            ),
            sum(differences),
            car_id,
        )

    alternative_id = min(qualifying, key=alternative_key)[0]
    result = {"changes": {}, "alternative_id": alternative_id}

    # Try copying any subset of permitted feature values from a qualifying car.
    qualifying_points = {point for _, point in qualifying}
    candidates = set()
    for point in qualifying_points:
        projections = [original]
        for i, name in enumerate(columns):
            if name in allowed_changes and point[i] != original[i]:
                projections += [
                    candidate[:i] + (point[i],) + candidate[i + 1:]
                    for candidate in projections
                ]
        candidates.update(projections[1:])

    def change_key(point):
        changed = [i for i, value in enumerate(point) if value != original[i]]
        cost = sum(
            allowed_changes[columns[i]] * difference(i, original[i], point[i])
            for i in changed
        )
        return cost, len(changed), point

    def distance(left, right):
        # Origin is categorical when comparing cars for goal prediction.
        return (
            sum(difference(i, left[i], right[i]) ** 2 for i in range(3))
            + (left[3] != right[3])
        )

    # Predict joint success only when the closest evidence favors cars that
    # meet all thresholds. Include the original car as evidence of failure.
    for point in sorted(candidates, key=change_key):
        if point in other_points:
            continue
        if point not in qualifying_points:
            nearest_success = min(
                distance(point, example) for example in qualifying_points
            )
            if any(
                distance(point, example) <= nearest_success
                for example in other_points
            ):
                continue

        result["changes"] = {
            name: value
            for name, old, value in zip(columns, original, point)
            if value != old
        }
        break

    return result
