from statistics import median


def justify(train, car, verdict):
    """Explain a recommendation using the car's measured goals."""
    reference = [row for row in train if row["car_id"] != car["car_id"]]
    if not reference:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no other cars to compare with this one.",
        }

    comparisons = []
    for name, label, direction in (
        ("Lbs-", "weight", -1),
        ("Acc+", "acceleration score", 1),
        ("Mpg+", "fuel economy", 1),
    ):
        values = [row[name] for row in reference]
        typical = median(values)
        actual = car[name]
        difference = actual - typical
        if difference == 0:
            continue

        # Put all goals on the same scale. Include the car in the range
        # so a value outside the reference range contributes at most one.
        span = max(max(values), actual) - min(min(values), actual)
        support = direction * difference / span
        comparisons.append((name, label, actual, typical, support))

    if not comparisons:
        return {
            "verdict": verdict,
            "features": [],
            "reason": (
                "The car matches the comparison median for weight, "
                "acceleration score, and fuel economy."
            ),
        }

    balance = sum(comparison[4] for comparison in comparisons)
    if balance > 1e-12:
        verdict = "accept"
    elif balance < -1e-12:
        verdict = "reject"

    sign = 1 if verdict == "accept" else -1
    supporting = sorted(
        (comparison for comparison in comparisons if sign * comparison[4] > 0),
        key=lambda comparison: abs(comparison[4]),
        reverse=True,
    )

    reasons = []
    for _, label, actual, typical, _ in supporting:
        relation = "lower" if actual < typical else "higher"
        unit = " MPG" if label == "fuel economy" else ""
        reasons.append(
            f"{label} is {actual}{unit}, {relation} than the "
            f"comparison median of {typical}{unit}"
        )

    return {
        "verdict": verdict,
        "features": [comparison[0] for comparison in supporting],
        "reason": ". ".join(reason.capitalize() for reason in reasons) + ".",
    }
