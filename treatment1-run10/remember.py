from math import fsum


def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    scales = []
    for column, maximize in goals:
        low = min(car[column] for car in train)
        high = max(car[column] for car in train)
        if high != low:
            ideal = high if maximize else low
            scales.append((column, ideal, high - low))

    # Measure squared distance from the ideal after scaling each goal to 0–1.
    ranked = []
    for car in train:
        distance = fsum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in scales
        )
        ranked.append((distance, car["car_id"]))

    ranked.sort()
    return {
        "best_ids": [car_id for _, car_id in ranked[:k]],
        "worst_ids": [car_id for _, car_id in ranked[::-1][:k]],
    }
