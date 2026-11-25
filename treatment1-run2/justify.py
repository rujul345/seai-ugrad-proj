from statistics import median


def justify(train, car, verdict):
    """Explain a recommendation using the car's measured goals."""
    goals = (
        ("Lbs-", -1, "weight", "lb", "lighter", "heavier"),
        ("Acc+", 1, "acceleration score", "", "higher", "lower"),
        ("Mpg+", 1, "fuel economy", "mpg", "higher", "lower"),
    )
    peers = [row for row in train if row["car_id"] != car["car_id"]]
    if not peers:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no other cars in the training set to compare with.",
        }

    evidence = []
    for name, direction, label, unit, better, worse in goals:
        values = [row[name] for row in peers]
        baseline = median(values)
        value = car[name]
        if value == baseline:
            continue

        # Include the evaluated car in the range so an outlier on one goal
        # cannot give that goal unbounded influence.
        span = max(max(values), value) - min(min(values), value)
        score = direction * (value - baseline) / span
        suffix = f" {unit}" if unit else ""
        comparison = better if score > 0 else worse
        detail = (
            f"{label} is {value}{suffix} "
            f"({comparison} than the training median of {baseline}{suffix})"
        )
        evidence.append((score, name, detail))

    total = sum(score for score, _, _ in evidence)
    if total > 1e-12:
        defended = "accept"
    elif total < -1e-12:
        defended = "reject"
    else:
        defended = verdict

    sign = 1 if defended == "accept" else -1
    support = [item for item in evidence if sign * item[0] > 0]
    support.sort(key=lambda item: abs(item[0]), reverse=True)

    if support:
        reason = "The car's " + "; ".join(detail for _, _, detail in support) + "."
        if abs(total) <= 1e-12:
            reason += " The weight, acceleration and fuel economy comparisons balance overall."
    else:
        reason = "The car matches the training medians for weight, acceleration and fuel economy."

    return {
        "verdict": defended,
        "features": [name for _, name, _ in support],
        "reason": reason,
    }
