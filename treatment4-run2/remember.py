def remember(train, k=10):
    """Return the IDs of the k best and k worst cars on the three goals."""
    if not train or k <= 0:
        return {"best_ids": [], "worst_ids": []}

    goals = (
        ("Lbs-", min, max),
        ("Acc+", max, min),
        ("Mpg+", max, min),
    )
    scales = []
    for column, ideal, adverse in goals:
        values = [car[column] for car in train]
        best = ideal(values)
        worst = adverse(values)
        if best != worst:
            scales.append((column, best, worst))

    def distance_from_ideal(car):
        # Squared normalized gaps give all goals equal weight and
        # penalize large shortfalls more than small ones.
        return sum(
            ((car[column] - best) / (worst - best)) ** 2
            for column, best, worst in scales
        )

    scored = [(distance_from_ideal(car), int(car["car_id"])) for car in train]
    best = sorted(scored)[:k]
    worst = sorted(scored, key=lambda entry: (-entry[0], entry[1]))[:k]
    return {
        "best_ids": [car_id for _, car_id in best],
        "worst_ids": [car_id for _, car_id in worst],
    }
