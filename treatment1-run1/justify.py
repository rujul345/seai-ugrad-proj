from math import fsum
from statistics import median


def justify(train, car, verdict):
    """Explain a recommendation using the car's measured goals."""
    goals = (
        ("Lbs-", "Weight", "lighter", "heavier", -1),
        ("Acc+", "Acceleration score", "higher", "lower", 1),
        ("Mpg+", "Fuel economy", "higher", "lower", 1),
    )

    comparisons = []
    for column, label, better, worse, direction in goals:
        if not train:
            break
        values = [example[column] for example in train]
        typical = median(values)
        value = car[column]
        if value == typical:
            continue

        # Include the car in the range so an outlier contributes at most one point.
        span = max(max(values), value) - min(min(values), value)
        score = direction * (value - typical) / span
        comparison = better if score > 0 else worse
        comparisons.append(
            (column, score, f"{label} is {value}, {comparison} than the training median of {typical}")
        )

    if not comparisons:
        if train:
            reason = "Weight, acceleration score, and fuel economy all match the training medians."
        else:
            reason = "There are no training cars to compare with this car."
        return {"verdict": verdict, "features": [], "reason": reason}

    balance = fsum(score for _, score, _ in comparisons)
    if balance > 0:
        verdict = "accept"
    elif balance < 0:
        verdict = "reject"

    sign = 1 if verdict == "accept" else -1
    supporting = sorted(
        (item for item in comparisons if sign * item[1] > 0),
        key=lambda item: -abs(item[1]),
    )
    return {
        "verdict": verdict,
        "features": [column for column, _, _ in supporting],
        "reason": ". ".join(reason for _, _, reason in supporting) + ".",
    }
