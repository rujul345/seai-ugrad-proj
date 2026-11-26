from statistics import median


def justify(train, car, verdict):
    """Explain the verdict using the car's measured goals and yard benchmarks."""
    goals = (
        ("Lbs-", "weight", "lb", -1),
        ("Acc+", "acceleration score", "", 1),
        ("Mpg+", "fuel economy", "mpg", 1),
    )
    peers = [known for known in train if known["car_id"] != car["car_id"]]
    if not peers:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no other cars in the training data for comparison.",
        }

    comparisons = []
    for name, label, unit, direction in goals:
        values = [known[name] for known in peers]
        benchmark = median(values)
        value = car[name]
        margin = direction * (value - benchmark)
        span = max(max(values), value) - min(min(values), value)
        score = margin / span if span else 0.0
        comparisons.append((name, label, unit, value, benchmark, score))

    # Give each goal equal weight after scaling it to its observed range.
    balance = sum(comparison[-1] for comparison in comparisons)
    if balance > 1e-12:
        verdict = "accept"
    elif balance < -1e-12:
        verdict = "reject"

    sign = 1 if verdict == "accept" else -1
    supporting = sorted(
        (comparison for comparison in comparisons if sign * comparison[-1] > 0),
        key=lambda comparison: -abs(comparison[-1]),
    )
    if not supporting:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "All three goal values match the medians of the other cars.",
        }

    statements = []
    for _, label, unit, value, benchmark, _ in supporting:
        comparison = "below" if value < benchmark else "above"
        suffix = f" {unit}" if unit else ""
        statements.append(
            f"Its {label} is {value}{suffix}, {comparison} "
            f"the peer median of {benchmark}{suffix}."
        )

    return {
        "verdict": verdict,
        "features": [comparison[0] for comparison in supporting],
        "reason": " ".join(statements),
    }
