from math import fsum


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars across all three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = []
    for column in ("Lbs-", "Acc+", "Mpg+"):
        low = min(car[column] for car in train)
        high = max(car[column] for car in train)
        if high > low:
            ideal = low if column.endswith("-") else high
            goals.append((column, ideal, high - low))

    # Measure squared distance from the ideal after scaling each goal to [0, 1].
    scored = [
        (
            fsum(((car[column] - ideal) / span) ** 2
                 for column, ideal, span in goals),
            car["car_id"],
        )
        for car in train
    ]
    scored.sort()

    return {
        "best_ids": [car_id for _, car_id in scored[:k]],
        "worst_ids": [car_id for _, car_id in scored[:-k-1:-1]],
    }
