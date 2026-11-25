from itertools import combinations


def fix(train, car, target, allowed_changes):
    """Find a low-cost feature change and a similar car that meets the target."""
    if not train:
        return {"changes": {}, "alternative_id": None}

    columns = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[column] for column in columns)
    rows = [
        (
            tuple(row[column] for column in columns),
            all(
                row[goal] >= threshold if goal.endswith("+")
                else row[goal] <= threshold
                for goal, threshold in target.items()
            ),
            row["car_id"],
        )
        for row in train
    ]
    suitable = [(values, car_id) for values, meets, car_id in rows if meets]
    if not suitable:
        return {"changes": {}, "alternative_id": None}

    spans = tuple(max(values) - min(values) for values in zip(
        *(values for values, _, _ in rows)
    ))

    def distance(left, right):
        return sum(
            abs(left[i] - right[i]) / spans[i]
            for i in range(3)
            if spans[i]
        ) + (left[3] != right[3])

    alternative_id = min(
        suitable, key=lambda item: (distance(original, item[0]), item[1])
    )[1]

    editable = [
        i for i, column in enumerate(columns)
        if column in allowed_changes
    ]
    candidates = {}
    for values, _ in suitable:
        different = [i for i in editable if values[i] != original[i]]
        for count in range(1, len(different) + 1):
            for indices in combinations(different, count):
                proposed = list(original)
                cost = 0.0
                for i in indices:
                    proposed[i] = values[i]
                    if spans[i]:
                        cost += (
                            allowed_changes[columns[i]]
                            * abs(proposed[i] - original[i]) / spans[i]
                        )
                candidates[tuple(proposed)] = (cost, count)

    # Group identical feature profiles so their observed outcomes vote together.
    profiles = {}
    for values, meets, _ in rows:
        profiles[values] = profiles.get(values, 0) + (1 if meets else -1)

    for proposed in sorted(candidates, key=lambda values: (
        candidates[values], distance(original, values), values
    )):
        if proposed in profiles:
            vote = profiles[proposed]
        else:
            nearest = float("inf")
            vote = 0
            for values, balance in profiles.items():
                gap = distance(proposed, values)
                if gap < nearest - 1e-12:
                    nearest = gap
                    vote = balance
                elif abs(gap - nearest) <= 1e-12:
                    vote += balance

        if vote > 0:
            return {
                "changes": {
                    columns[i]: proposed[i]
                    for i in editable
                    if proposed[i] != original[i]
                },
                "alternative_id": alternative_id,
            }

    return {"changes": {}, "alternative_id": alternative_id}
