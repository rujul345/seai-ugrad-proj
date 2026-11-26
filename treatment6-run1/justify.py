from itertools import chain
from math import fsum

import ezr


def justify(train, car, verdict):
    """Defend a verdict using the car's measured goals."""
    goals = ("Lbs-", "Acc+", "Mpg+")
    rows = ([known[name] for name in goals] for known in train)
    table = ezr.Tbl(chain([goals], rows))

    if not table.rows:
        mpg = car["Mpg+"]
        decision = "accept" if mpg >= 30 else "reject"
        comparison = "meets" if decision == "accept" else "falls below"
        return {
            "verdict": decision,
            "features": ["Mpg+"],
            "reason": f"Its {mpg} mpg {comparison} the 30 mpg minimum.",
        }

    # Compare each squared gap from the ideal with the gap at the yard mean.
    evidence = {}
    for col in table.y:
        value = car[col.txt]
        average = ezr.mid(col)
        gap = abs(ezr.norm(col, value) - col.goal)
        evidence[col.txt] = (0.25 - gap * gap, average)

    balance = fsum(score for score, _ in evidence.values())
    if balance > 0:
        decision = "accept"
    elif balance < 0:
        decision = "reject"
    else:
        decision = verdict

    sign = 1 if decision == "accept" else -1
    features = sorted(
        (name for name in goals if sign * evidence[name][0] > 0),
        key=lambda name: sign * evidence[name][0],
        reverse=True,
    )

    labels = {"Lbs-": "Weight", "Acc+": "Acceleration score", "Mpg+": "Fuel economy"}
    units = {"Lbs-": " lb", "Acc+": "", "Mpg+": " mpg"}
    comparisons = []
    for name in features:
        value = car[name]
        average = evidence[name][1]
        relation = "below" if value < average else "above"
        comparisons.append(
            f"{labels[name]} is {value}{units[name]}, {relation} "
            f"the yard average of {average:.4g}{units[name]}"
        )

    if comparisons:
        reason = ". ".join(comparisons) + "."
    else:
        decision = "reject"
        reason = (
            "Its weight, acceleration score, and fuel economy match the "
            "yard averages, giving no measured advantage to recommend it."
        )

    return {"verdict": decision, "features": features, "reason": reason}
