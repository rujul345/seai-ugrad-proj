from math import fsum
from statistics import median


def justify(train, car, verdict):
    """Explain a verdict using the car's measured goals and training medians."""
    if not train:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no training cars to use as a benchmark.",
        }

    goals = (
        ("Lbs-", "weight", " lb", False),
        ("Acc+", "acceleration score", "", True),
        ("Mpg+", "fuel economy", " mpg", True),
    )
    comparisons = []
    for name, label, unit, higher_is_better in goals:
        values = [row[name] for row in train]
        low, high = min(values), max(values)
        if low == high:
            continue

        typical = median(values)
        actual = car[name]
        ideal = high if higher_is_better else low
        span = high - low
        typical_gap = (typical - ideal) / span
        actual_gap = (actual - ideal) / span
        # Measure how much this goal improves on the median car's
        # squared distance to the ideal used by remember().
        support = (typical_gap - actual_gap) * (typical_gap + actual_gap)
        comparisons.append((support, name, label, unit, actual, typical))

    balance = fsum(item[0] for item in comparisons)
    if balance > 1e-12:
        defended = "accept"
    elif balance < -1e-12:
        defended = "reject"
    else:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "The measured goals give no overall edge over the training medians.",
        }

    sign = 1 if defended == "accept" else -1
    supporting = sorted(
        (item for item in comparisons if sign * item[0] > 0),
        key=lambda item: sign * item[0],
        reverse=True,
    )
    features = []
    details = []
    for _, name, label, unit, actual, typical in supporting:
        features.append(name)
        relation = "below" if actual < typical else "above"
        details.append(
            f"{label} is {actual}{unit}, {relation} the training median "
            f"of {typical}{unit}"
        )

    opening = (
        "Recommend this car because its "
        if defended == "accept"
        else "Advise against this car because its "
    )
    if len(details) == 1:
        evidence = details[0]
    else:
        evidence = ", and its ".join(details)

    reason = opening + evidence + "."
    if any(sign * item[0] < 0 for item in comparisons):
        reason += (
            " These differences outweigh the trade-offs on the other goals "
            "when each goal is measured on its training range."
        )
    return {"verdict": defended, "features": features, "reason": reason}
