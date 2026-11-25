from statistics import median


def justify(train, car, verdict):
    """Explain the car's verdict using its measured goals and training benchmarks."""
    goals = (
        ("Lbs-", "weight", "lb", False),
        ("Acc+", "acceleration score", "", True),
        ("Mpg+", "fuel economy", "mpg", True),
    )
    comparisons = []

    for column, label, unit, maximize in goals:
        values = [row[column] for row in train]
        if not values:
            continue

        low, high = min(values), max(values)
        typical = median(values)
        actual = car[column]
        span = high - low
        if span == 0:
            if actual == typical:
                continue
            span = abs(actual - typical)

        improvement = (actual - typical) / span
        if not maximize:
            improvement = -improvement

        comparisons.append((improvement, column, label, unit, actual, typical))

    balance = sum(entry[0] for entry in comparisons)
    if abs(balance) <= 1e-12:
        if not train:
            reason = "There are no training cars to establish a comparison."
        elif any(entry[0] for entry in comparisons):
            reason = "Compared with the training medians, the car's advantages and disadvantages balance out after adjusting for each goal's range."
        else:
            reason = "The car matches the training medians for weight, acceleration score, and fuel economy."
        return {"verdict": verdict, "features": [], "reason": reason}

    defended = "accept" if balance > 0 else "reject"
    direction = 1 if defended == "accept" else -1
    supporting = [entry for entry in comparisons if direction * entry[0] > 0]
    supporting.sort(key=lambda entry: -direction * entry[0])

    features = []
    details = []
    for _, column, label, unit, actual, typical in supporting:
        features.append(column)
        suffix = f" {unit}" if unit else ""
        comparison = "below" if actual < typical else "above"
        details.append(
            f"{label} of {actual}{suffix} ({comparison} the median of "
            f"{typical}{suffix})"
        )

    outcome = "Recommend" if defended == "accept" else "Advise against"
    reason = f"{outcome} this car based on its " + ", ".join(details) + "."
    return {"verdict": defended, "features": features, "reason": reason}
