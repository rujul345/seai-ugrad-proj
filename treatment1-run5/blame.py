def blame(train, car, direction):
    """Rank the car's input features by their association with MPG."""
    if not train:
        return {"features": []}

    columns = ("Clndrs", "Volume", "Model", "origin")
    targets = [row["Mpg+"] for row in train]
    baseline = sum(targets) / len(targets)
    minimum_neighbors = max(1, (len(train) + 9) // 10)
    sign = -1 if direction == "poor" else 1
    scores = {}

    for column in columns:
        value = car[column]
        if value is None:
            continue

        observed = [
            (row[column], target)
            for row, target in zip(train, targets)
            if row[column] is not None
        ]
        if not observed:
            continue

        if column == "origin":
            nearby = [target for other, target in observed if other == value]
        else:
            # Include all ties at the neighborhood boundary so row order
            # cannot affect the score.
            distances = [
                (abs(other - value), target) for other, target in observed
            ]
            neighbor_count = min(minimum_neighbors, len(distances))
            cutoff = sorted(distance for distance, _ in distances)[
                neighbor_count - 1
            ]
            nearby = [
                target for distance, target in distances if distance <= cutoff
            ]

        if not nearby or len(nearby) == len(observed):
            continue

        # Shrink small groups toward the overall mean.
        score = sign * (sum(nearby) - len(nearby) * baseline) / (len(nearby) + 5)
        if score > 1e-12:
            scores[column] = score

    return {"features": sorted(scores, key=scores.__getitem__, reverse=True)}
