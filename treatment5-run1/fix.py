import ezr


def fix(train, car, target, allowed_changes):
    """Find the least-cost supported edit and the closest qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    names = ("Clndrs", "Volume", "Model", "origin")

    def meets_target(row):
        return all(
            row[name] >= threshold if name.endswith("+") else row[name] <= threshold
            for name, threshold in target.items()
        )

    qualifying = [row for row in train if meets_target(row)]
    if not qualifying:
        return result

    original = tuple(car[name] for name in names)
    spans = [
        max(row[name] for row in train) - min(row[name] for row in train)
        for name in names
    ]
    # Use unit scale for a constant column if the query differs from that value.
    scales = [
        allowed_changes.get(name, 1.0) / (span or 1)
        for name, span in zip(names, spans)
    ]

    def inputs(row):
        return tuple(row[name] for name in names)

    def cost(point):
        return sum(
            scale * abs(new - old)
            for scale, new, old in zip(scales, point, original)
        )

    result["alternative_id"] = min(
        qualifying, key=lambda row: (cost(inputs(row)), row["car_id"])
    )["car_id"]

    editable = [i for i, name in enumerate(names) if name in allowed_changes]
    if not editable or meets_target(car):
        return result

    columns = [
        ezr.adds((row[name] for row in train), ezr.Num(name))
        for name in names[:3]
    ]
    normalized = [
        {
            value: ezr.norm(col, value)
            for value in {row[col.txt] for row in train} | {car[col.txt]}
        }
        for col in columns
    ]

    def features(point):
        return (
            normalized[0][point[0]],
            normalized[1][point[1]],
            normalized[2][point[2]],
            point[3],
        )

    # Use the measured car as an additional reference for nearby edits.
    examples = [(features(inputs(row)), meets_target(row)) for row in train]
    examples.append((features(original), False))

    def predicted_to_meet(point):
        cylinders, volume, year, origin = features(point)
        # Predict from the closest measured input configuration. A failing
        # measurement takes precedence when configurations are equally close.
        _, passes = min(
            (
                (cylinders - c) ** 2
                + (volume - v) ** 2
                + (year - y) ** 2
                + (origin != o),
                passes,
            )
            for (c, v, y, o), passes in examples
        )
        return passes

    # Try every subset of the editable differences from each qualifying car.
    candidates = set()
    for row in qualifying:
        donor = inputs(row)
        differing = [i for i in editable if donor[i] != original[i]]
        for mask in range(1, 1 << len(differing)):
            point = list(original)
            for bit, i in enumerate(differing):
                if mask & (1 << bit):
                    point[i] = donor[i]
            candidates.add(tuple(point))

    def edit_order(point):
        return cost(point), sum(a != b for a, b in zip(point, original)), point

    for point in sorted(candidates, key=edit_order):
        if predicted_to_meet(point):
            result["changes"] = {
                names[i]: point[i] for i in editable if point[i] != original[i]
            }
            break

    return result
