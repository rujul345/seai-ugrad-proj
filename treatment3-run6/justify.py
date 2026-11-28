from math import fsum
from statistics import median


def justify(train, car, verdict):
    """Explain a verdict using the car's measured goals and training medians."""
    goals = (
        ("Lbs-", "Weight", "lb", -1),
        ("Acc+", "Acceleration rating", "", 1),
        ("Mpg+", "Fuel economy", "mpg", 1),
    )
    comparisons = []
    if train:
        for name, label, unit, direction in goals:
            values = [row[name] for row in train]
            typical = median(values)
            value = car[name]
            difference = value - typical
            if difference == 0:
                continue

            # Include the target so a departure from a constant goal still counts.
            span = max(max(values), value) - min(min(values), value)
            contribution = direction * difference / span
            comparisons.append((name, label, unit, value, typical, contribution))

    # Give each goal equal weight after scaling to its range.
    score = fsum(comparison[-1] for comparison in comparisons)
    if score > 0:
        verdict = "accept"
    elif score < 0:
        verdict = "reject"

    sign = 1 if verdict == "accept" else -1
    supporting = sorted(
        (comparison for comparison in comparisons if sign * comparison[-1] > 0),
        key=lambda comparison: -abs(comparison[-1]),
    )

    features = []
    reasons = []
    for name, label, unit, value, typical, _ in supporting:
        features.append(name)
        suffix = f" {unit}" if unit else ""
        relation = "below" if value < typical else "above"
        reasons.append(
            f"{label} is {value}{suffix}, {relation} the training median "
            f"of {typical}{suffix}."
        )

    if not train:
        reason = "There are no training cars to use as a benchmark."
    elif not supporting:
        reason = "The car matches the training medians for all three goals."
    else:
        if score == 0:
            reasons.append("The gains and drawbacks balance across the three goals.")
        elif len(supporting) < len(comparisons):
            if verdict == "accept":
                reasons.append("On an equal-weight comparison, these gains outweigh the drawbacks.")
            else:
                reasons.append("On an equal-weight comparison, these drawbacks outweigh the gains.")
        reason = " ".join(reasons)

    return {"verdict": verdict, "features": features, "reason": reason}
