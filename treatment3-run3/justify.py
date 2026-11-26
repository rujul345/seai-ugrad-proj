from math import fsum, isclose
from statistics import median


def justify(train, car, verdict):
    """Explain a verdict using the car's measured goals and training medians."""
    if not train:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no comparison cars to support either verdict.",
        }

    evidence = []
    for column, label, unit, maximize in (
        ("Lbs-", "Weight", " lb", False),
        ("Acc+", "Acceleration score", "", True),
        ("Mpg+", "Fuel economy", " mpg", True),
    ):
        values = [vehicle[column] for vehicle in train]
        low, high = min(values), max(values)
        span = high - low
        if not span:
            continue

        typical = median(values)
        actual = car[column]
        ideal = high if maximize else low
        direction = 1 if maximize else -1
        typical_gap = direction * (ideal - typical) / span
        actual_gap = max(0.0, direction * (ideal - actual) / span)
        advantage = (typical_gap - actual_gap) * (typical_gap + actual_gap)
        evidence.append((advantage, column, label, unit, actual, typical))

    balance = fsum(item[0] for item in evidence)
    if isclose(balance, 0.0, abs_tol=1e-12):
        if any(item[0] != 0 for item in evidence):
            reason = (
                "The advantages and drawbacks balance out when weight, "
                "acceleration score, and fuel economy are weighted equally."
            )
        elif evidence:
            reason = "The goals that vary provide no advantage or drawback against the training medians."
        else:
            reason = "Weight, acceleration score, and fuel economy are constant across the comparison cars."
        return {"verdict": verdict, "features": [], "reason": reason}

    defended = "accept" if balance > 0 else "reject"
    sign = 1 if defended == "accept" else -1
    supporting = sorted(
        (item for item in evidence if sign * item[0] > 0),
        key=lambda item: -sign * item[0],
    )
    comparisons = []
    for _, _, label, unit, actual, typical in supporting:
        comparison = "above" if actual > typical else "below"
        comparisons.append(
            f"{label} is {actual}{unit}, {comparison} the training median "
            f"of {typical}{unit}."
        )

    if any(sign * item[0] < 0 for item in evidence):
        if defended == "accept":
            comparisons.append("These advantages outweigh the drawbacks on the other goals.")
        else:
            comparisons.append("These drawbacks outweigh the advantages on the other goals.")

    return {
        "verdict": defended,
        "features": [item[1] for item in supporting],
        "reason": " ".join(comparisons),
    }
