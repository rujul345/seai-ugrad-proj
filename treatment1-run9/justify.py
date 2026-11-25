from math import fsum, isclose
from statistics import median


def justify(train, car, verdict):
    """Explain a verdict using the car's measured goals and training medians."""
    if not train:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no comparison cars to support a verdict.",
        }

    goals = (
        ("Lbs-", "weight", True),
        ("Acc+", "acceleration figure", False),
        ("Mpg+", "fuel economy", False),
    )
    comparisons = []
    for column, label, minimize in goals:
        values = [row[column] for row in train]
        reference = median(values)
        value = car[column]
        if value == reference:
            continue

        low = min(value, min(values))
        high = max(value, max(values))
        ideal = low if minimize else high
        span = high - low
        car_gap = abs(value - ideal) / span
        reference_gap = abs(reference - ideal) / span
        advantage = reference_gap ** 2 - car_gap ** 2
        relation = "below" if value < reference else "above"
        detail = f"{label} is {value:g}, {relation} the yard median of {reference:g}"
        comparisons.append((advantage, column, detail))

    if not comparisons:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "The car matches the yard median on all three goals.",
        }

    favorable = fsum(score for score, _, _ in comparisons if score > 0)
    unfavorable = fsum(-score for score, _, _ in comparisons if score < 0)
    if isclose(favorable, unfavorable, rel_tol=1e-12):
        defended = verdict
    else:
        defended = "accept" if favorable > unfavorable else "reject"

    direction = 1 if defended == "accept" else -1
    supporting = sorted(
        (entry for entry in comparisons if direction * entry[0] > 0),
        key=lambda entry: -abs(entry[0]),
    )
    details = [detail for _, _, detail in supporting]
    if len(details) == 1:
        evidence = details[0]
    else:
        evidence = ", ".join(details[:-1]) + ", and " + details[-1]

    action = "Recommending" if defended == "accept" else "Passing on"
    return {
        "verdict": defended,
        "features": [column for _, column, _ in supporting],
        "reason": f"{action} this car is supported by its measured results. Its {evidence}.",
    }
