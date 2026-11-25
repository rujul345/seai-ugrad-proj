def fix(train, car, target, allowed_changes):
    """Find a low-cost feature change and a nearby car that meets the target."""
    if not train:
        return {"changes": {}, "alternative_id": None}

    columns = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[column] for column in columns)
    rows = [tuple(example[column] for column in columns) for example in train]
    spans = [max(values) - min(values) for values in zip(*rows)]

    def meets_target(example):
        return all(
            example[column] <= threshold
            if column.endswith("-")
            else example[column] >= threshold
            for column, threshold in target.items()
        )

    # The subject's measured failure is not evidence about its edited features.
    references = [
        (row, example["car_id"], meets_target(example))
        for row, example in zip(rows, train)
        if example["car_id"] != car["car_id"]
    ]
    passing = [(row, car_id) for row, car_id, passes in references if passes]
    if not passing:
        return {"changes": {}, "alternative_id": None}

    def distance(first, second):
        # Origin is a category for similarity, even though its cost is numeric.
        return sum(
            abs(first[i] - second[i]) / (spans[i] or 1)
            for i in range(3)
        ) + (first[3] != second[3])

    _, alternative_id = min(
        passing, key=lambda item: (distance(original, item[0]), item[1])
    )

    editable = [
        i for i, column in enumerate(columns) if column in allowed_changes
    ]
    candidates = {}
    for donor, _ in passing:
        # Try each subset of edits from a car with measured passing goals.
        # Preserve the donor's combinations when changing multiple features.
        different = [i for i in editable if donor[i] != original[i]]
        for mask in range(1, 1 << len(different)):
            edited = list(original)
            changed = []
            for bit, i in enumerate(different):
                if mask & (1 << bit):
                    edited[i] = donor[i]
                    changed.append(i)
            row = tuple(edited)
            if row not in candidates:
                cost = sum(
                    allowed_changes[columns[i]]
                    * abs(row[i] - original[i])
                    / (spans[i] or 1)
                    for i in changed
                )
                candidates[row] = (cost, len(changed))

    for row in sorted(candidates, key=lambda row: (*candidates[row], row)):
        # Use the measured outcomes of the nearest feature matches.
        nearest = float("inf")
        votes = 0
        for reference, _, passes in references:
            gap = distance(row, reference)
            vote = 1 if passes else -1
            if gap < nearest:
                nearest = gap
                votes = vote
            elif gap == nearest:
                votes += vote

        if votes > 0:
            changes = {
                columns[i]: row[i]
                for i in editable
                if row[i] != original[i]
            }
            return {"changes": changes, "alternative_id": alternative_id}

    return {"changes": {}, "alternative_id": alternative_id}
