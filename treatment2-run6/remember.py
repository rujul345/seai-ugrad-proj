def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    ranges = []
    for column, maximize in goals:
        values = [car[column] for car in train]
        low, high = min(values), max(values)
        if high > low:
            ideal = high if maximize else low
            ranges.append((column, ideal, high - low))

    scores = []
    for car in train:
        # Measure squared distance to the ideal, weighting each goal equally.
        distance = sum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in ranges
        )
        scores.append((distance, car["car_id"]))

    best = sorted(scores)[:k]
    worst = sorted(scores, key=lambda entry: (-entry[0], entry[1]))[:k]
    return {
        "best_ids": [car_id for _, car_id in best],
        "worst_ids": [car_id for _, car_id in worst],
    }
