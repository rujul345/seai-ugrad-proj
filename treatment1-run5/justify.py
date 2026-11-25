def justify(train, car, verdict):
    """Explain a recommendation using the car's measured goals."""
    if not train:
        return {
            "verdict": "reject",
            "features": [],
            "reason": "I would hold off because there are no cars to compare it with.",
        }

    goals = (
        ("Lbs-", "weight", "lb", -1),
        ("Acc+", "acceleration score", "", 1),
        ("Mpg+", "fuel economy", "MPG", 1),
    )
    comparisons = []
    for column, label, unit, direction in goals:
        values = [row[column] for row in train]
        average = sum(values) / len(values)
        value = car[column]
        difference = direction * (value - average)
        if difference == 0:
            continue

        # Compare goals on the same scale, including departures from a
        # benchmark where every training car has the same value.
        span = max(values) - min(values)
        score = difference / (span or abs(difference))
        comparisons.append((score, column, label, unit, value, average))

    if not comparisons:
        return {
            "verdict": "reject",
            "features": [],
            "reason": (
                "Its weight, acceleration score, and fuel economy all match "
                "the yard averages, so I would hold off on recommending it."
            ),
        }

    total = sum(item[0] for item in comparisons)
    if total > 1e-12:
        defended = "accept"
    elif total < -1e-12:
        defended = "reject"
    else:
        defended = verdict

    sign = 1 if defended == "accept" else -1
    support = sorted(
        (item for item in comparisons if sign * item[0] > 0),
        key=lambda item: abs(item[0]),
        reverse=True,
    )
    details = []
    for _, _, label, unit, value, average in support:
        relation = "below" if value < average else "above"
        suffix = f" {unit}" if unit else ""
        # Keep enough precision to distinguish values close to the benchmark.
        benchmark = f"{average:.6g}"
        if float(benchmark) == float(value):
            benchmark = str(average)
        details.append(
            f"{label} is {value}{suffix}, {relation} the yard average "
            f"of {benchmark}{suffix}"
        )

    if len(details) > 1:
        explanation = "; ".join(details[:-1]) + "; and " + details[-1]
    else:
        explanation = details[0]
    recommendation = (
        "I would recommend it" if defended == "accept" else "I would pass on it"
    )
    return {
        "verdict": defended,
        "features": [item[1] for item in support],
        "reason": f"{recommendation}. Its {explanation}.",
    }
