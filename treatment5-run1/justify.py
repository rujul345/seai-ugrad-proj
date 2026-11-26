import ezr


def justify(train, car, verdict):
    """Explain a verdict using the car's measured goals and training averages."""
    goals = (
        ("Lbs-", "weight"),
        ("Acc+", "acceleration score"),
        ("Mpg+", "fuel economy"),
    )
    peers = [row for row in train if row["car_id"] != car["car_id"]]
    if not peers:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no other cars in the training set for comparison.",
        }

    evidence = []
    for name, label in goals:
        column = ezr.adds((row[name] for row in peers), ezr.Num(name))
        value = car[name]
        average = ezr.mid(column)
        ideal = column.goal
        # Compare squared goal gaps to the gaps of a car with average values.
        support = (0.5 - ideal) ** 2 - (ezr.norm(column, value) - ideal) ** 2
        evidence.append((support, name, label, value, average))

    balance = sum(item[0] for item in evidence)
    if balance > 1e-12:
        verdict = "accept"
    elif balance < -1e-12:
        verdict = "reject"

    sign = 1 if verdict == "accept" else -1
    supporting = sorted(
        (item for item in evidence if sign * item[0] > 1e-12),
        key=lambda item: -sign * item[0],
    )
    if not supporting:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "The car's weight, acceleration score, and fuel economy match the training averages.",
        }

    comparisons = [
        f"{label} is {value:g} versus a training average of {average:.6g}"
        for _, _, label, value, average in supporting
    ]
    reason = " and ".join(comparisons) + "."
    reason = reason[0].upper() + reason[1:]
    if abs(balance) <= 1e-12:
        reason += " Across all three measures, the gains and drawbacks balance out."

    return {
        "verdict": verdict,
        "features": [name for _, name, _, _, _ in supporting],
        "reason": reason,
    }
