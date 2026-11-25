from statistics import median


def justify(train, car, verdict):
    """Explain a verdict using the car's measured goals and training medians."""
    goals = (
        ("Lbs-", "weight", "lb", -1, "lighter", "heavier"),
        ("Acc+", "acceleration score", "", 1, "higher", "lower"),
        ("Mpg+", "fuel economy", "mpg", 1, "higher", "lower"),
    )
    evidence = []

    for column, label, unit, direction, favorable, unfavorable in goals:
        values = [row[column] for row in train if row["car_id"] != car["car_id"]]
        if not values:
            continue

        typical = median(values)
        actual = car[column]
        span = max(max(values), actual) - min(min(values), actual)
        if not span or actual == typical:
            continue

        score = direction * (actual - typical) / span
        comparison = favorable if score > 0 else unfavorable
        suffix = f" {unit}" if unit else ""
        detail = (
            f"{label} is {comparison} at {actual}{suffix} "
            f"(training median {typical}{suffix})"
        )
        evidence.append((score, column, detail))

    total = sum(score for score, _, _ in evidence)
    if total > 1e-12:
        verdict = "accept"
    elif total < -1e-12:
        verdict = "reject"

    sign = 1 if verdict == "accept" else -1
    supporting = sorted(
        (item for item in evidence if sign * item[0] > 0),
        key=lambda item: -abs(item[0]),
    )

    if not evidence:
        reason = "There is no difference from the available training medians to support a verdict."
    else:
        details = ". ".join(
            detail[0].upper() + detail[1:] for _, _, detail in supporting
        )
        reason = details + "."
        if abs(total) <= 1e-12:
            reason += " The advantages and disadvantages balance overall."

    return {
        "verdict": verdict,
        "features": [column for _, column, _ in supporting],
        "reason": reason,
    }
