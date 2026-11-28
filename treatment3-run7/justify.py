from math import fsum
from statistics import median


def justify(train, car, verdict):
    """Explain a defensible verdict using the car's measured goals."""
    goals = (
        ("Lbs-", "weight", "lb", -1),
        ("Acc+", "acceleration score", "", 1),
        ("Mpg+", "fuel economy", "mpg", 1),
    )

    if not train:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no training cars to establish a comparison.",
        }

    comparisons = []
    for column, label, unit, direction in goals:
        values = [row[column] for row in train]
        typical = median(values)
        value = car[column]
        span = max(values) - min(values)
        # For a constant goal, a departure from the shared value counts
        # as a full-range difference in the corresponding direction.
        if not span:
            span = abs(value - typical) or 1
        score = direction * (value - typical) / span
        comparisons.append((score, column, label, unit, value, typical))

    balance = fsum(score for score, *_ in comparisons)
    if balance > 1e-12:
        defended = "accept"
    elif balance < -1e-12:
        defended = "reject"
    else:
        defended = verdict

    sign = 1 if defended == "accept" else -1
    supporting = sorted(
        (item for item in comparisons if sign * item[0] > 0),
        key=lambda item: -sign * item[0],
    )

    details = []
    for _, _, label, unit, value, typical in supporting:
        relation = "below" if value < typical else "above"
        suffix = f" {unit}" if unit else ""
        details.append(
            f"{label} is {value}{suffix}, {relation} the yard median "
            f"of {typical}{suffix}"
        )

    if not details:
        reason = "The car matches the yard median on all three goals."
    else:
        reason = (" and ".join(details) if len(details) <= 2 else
                  ", ".join(details[:-1]) + ", and " + details[-1])
        reason = reason[0].upper() + reason[1:] + "."
        if abs(balance) <= 1e-12:
            reason += " The three goals balance out after scaling by their yard ranges."
        elif any(sign * item[0] < 0 for item in comparisons):
            reason += " These differences outweigh the trade-offs after scaling by yard ranges."

    return {
        "verdict": defended,
        "features": [column for _, column, *_ in supporting],
        "reason": reason,
    }
