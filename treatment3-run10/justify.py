from statistics import median


def justify(train, car, verdict):
    """Explain a recommendation using the car's measured weight, acceleration, and MPG."""
    goals = (
        ("Lbs-", "weight", "lb", False),
        ("Acc+", "acceleration score", "", True),
        ("Mpg+", "fuel economy", "MPG", True),
    )
    contributions = []
    for column, label, unit, maximize in goals:
        values = [row[column] for row in train]
        if not values:
            continue
        low, high = min(values), max(values)
        span = high - low
        if not span:
            continue

        typical = median(values)
        value = car[column]
        if maximize:
            typical_shortfall = (high - typical) / span
            car_shortfall = max(0, high - value) / span
        else:
            typical_shortfall = (typical - low) / span
            car_shortfall = max(0, value - low) / span

        advantage = typical_shortfall ** 2 - car_shortfall ** 2
        contributions.append((advantage, column, label, unit, value, typical))

    balance = sum(item[0] for item in contributions)
    tolerance = 1e-12
    if balance > tolerance:
        defended = "accept"
        reason = "On balance, this car beats the yard's median benchmarks."
    elif balance < -tolerance:
        defended = "reject"
        reason = "On balance, this car falls short of the yard's median benchmarks."
    else:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "The available weight, acceleration, and MPG comparisons give neither verdict a clear edge.",
        }

    direction = 1 if defended == "accept" else -1
    supporting = sorted(
        (item for item in contributions if direction * item[0] > 0),
        key=lambda item: -direction * item[0],
    )
    details = []
    for _, _, label, unit, value, typical in supporting:
        suffix = f" {unit}" if unit else ""
        comparison = "below" if value < typical else "above"
        details.append(
            f"Its {label} of {value}{suffix} is {comparison} "
            f"the yard median of {typical}{suffix}."
        )

    return {
        "verdict": defended,
        "features": [column for _, column, _, _, _, _ in supporting],
        "reason": " ".join([reason, *details]),
    }
