from math import fsum
from statistics import median


def justify(train, car, verdict):
    """Defend a buyer verdict using the car's measured goals."""
    if not train:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "No comparison cars are available to support a recommendation.",
        }

    goals = (
        ("Lbs-", "weight", " lb", -1),
        ("Acc+", "acceleration score", "", 1),
        ("Mpg+", "fuel economy", " mpg", 1),
    )
    evidence = []
    for column, label, unit, direction in goals:
        values = [row[column] for row in train]
        benchmark = median(values)
        value = car[column]
        if value == benchmark:
            continue

        # Include the target in the range so a goal can supply evidence even
        # when every training car has the same value.
        span = max(max(values), value) - min(min(values), value)
        score = direction * (value - benchmark) / span
        evidence.append((score, column, label, unit, value, benchmark))

    balance = fsum(item[0] for item in evidence)
    if balance > 0:
        verdict = "accept"
    elif balance < 0:
        verdict = "reject"

    sign = 1 if verdict == "accept" else -1
    supporting = sorted(
        (item for item in evidence if sign * item[0] > 0),
        key=lambda item: -abs(item[0]),
    )

    if not supporting:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "The car matches the comparison median on all three goals.",
        }

    comparisons = []
    for _, _, label, unit, value, benchmark in supporting:
        relation = "below" if value < benchmark else "above"
        comparisons.append(
            f"{label} is {value}{unit}, {relation} the median of "
            f"{benchmark}{unit}"
        )

    if balance == 0:
        opening = "The goals balance overall. The case for this verdict is that"
    elif len(supporting) < len(evidence):
        opening = (
            "On a common scale, the advantages outweigh the drawbacks."
            if verdict == "accept"
            else "On a common scale, the drawbacks outweigh the advantages."
        )
        opening += " The supporting comparisons show that"
    else:
        opening = (
            "I recommend this car because"
            if verdict == "accept"
            else "I advise against this car because"
        )

    if len(comparisons) == 1:
        comparison_text = comparisons[0]
    else:
        comparison_text = ", ".join(comparisons[:-1]) + ", and " + comparisons[-1]

    return {
        "verdict": verdict,
        "features": [item[1] for item in supporting],
        "reason": f"{opening} {comparison_text}.",
    }
