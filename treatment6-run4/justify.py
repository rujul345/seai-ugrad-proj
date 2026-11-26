from math import fsum

import ezr


def justify(train, car, verdict):
    """Explain a verdict using the car's measured goals."""
    goals = ("Lbs-", "Acc+", "Mpg+")
    labels = ("weight", "acceleration score", "fuel economy")
    rows = [
        [other[name] for name in goals]
        for other in train
        if other["car_id"] != car["car_id"]
    ]
    if not rows:
        return {
            "verdict": "reject",
            "features": [],
            "reason": "There are no other cars to compare with this one.",
        }

    table = ezr.Tbl([list(goals), *rows])
    comparisons = []
    for col, label in zip(table.y, labels):
        value = car[col.txt]
        average = ezr.mid(col)
        # Measure each goal's improvement over the average car on the
        # same normalized squared-distance scale used by ezr.ydist.
        baseline = (ezr.norm(col, average) - col.goal) ** 2
        actual = (ezr.norm(col, value) - col.goal) ** 2
        comparisons.append((baseline - actual, col.txt, label, value, average))

    improvement = fsum(item[0] for item in comparisons)
    if abs(improvement) <= 1e-12:
        return {
            "verdict": "reject",
            "features": [],
            "reason": (
                "Across weight, acceleration, and fuel economy, this car "
                "scores about the same as a car with the training averages."
            ),
        }

    defended = "accept" if improvement > 0 else "reject"
    direction = 1 if defended == "accept" else -1
    support = sorted(
        (item for item in comparisons if direction * item[0] > 0),
        key=lambda item: abs(item[0]),
        reverse=True,
    )
    details = []
    for _, _, label, value, average in support:
        relation = "below" if value < average else "above"
        details.append(f"{label} is {value}, {relation} the average of {average:.6g}")

    comparison = "better" if defended == "accept" else "worse"
    opening = (
        f"This car scores {comparison} overall than a car with the training averages."
        if defended == verdict
        else f"The measured goals support a {defended} verdict because this car "
        f"scores {comparison} overall than a car with the training averages."
    )
    evidence = ". ".join(detail[0].upper() + detail[1:] for detail in details)
    return {
        "verdict": defended,
        "features": [item[1] for item in support],
        "reason": f"{opening} {evidence}.",
    }
