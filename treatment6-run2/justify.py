import ezr


def justify(train, car, verdict):
    """Explain an accept or reject verdict using the car's measured goals."""
    goals = ["Lbs-", "Acc+", "Mpg+"]
    labels = ["weight", "acceleration score", "fuel economy"]
    if not train:
        return {
            "verdict": "reject",
            "features": [],
            "reason": "There are no yard cars to use as a benchmark for a recommendation.",
        }

    table = ezr.Tbl([goals, *([row[name] for name in goals] for row in train)])
    values = [car[name] for name in goals]
    # Each margin is the improvement in squared distance from the ideal
    # relative to a car with the training mean on that goal.
    margins = [
        (0.5 - col.goal) ** 2
        - (ezr.norm(col, value) - col.goal) ** 2
        for col, value in zip(table.y, values)
    ]
    total = sum(margins)
    if abs(total) <= 1e-12:
        return {
            "verdict": verdict,
            "features": [],
            "reason": (
                "The weight, acceleration score, and fuel economy together "
                "tie the yard-average benchmark, so they do not favor either verdict."
            ),
        }

    defended = "accept" if total > 0 else "reject"
    sign = 1 if defended == "accept" else -1
    supporting = sorted(
        (i for i, margin in enumerate(margins) if sign * margin > 0),
        key=lambda i: abs(margins[i]),
        reverse=True,
    )
    comparisons = []
    for i in supporting:
        value = values[i]
        average = table.y[i].mu
        relation = "below" if value < average else "above"
        comparisons.append(
            f"{labels[i]} of {value} ({relation} the yard average of {average:.6g})"
        )

    direction = "closer to" if defended == "accept" else "farther from"
    return {
        "verdict": defended,
        "features": [goals[i] for i in supporting],
        "reason": (
            f"Overall, this car is {direction} the ideal of low weight, high "
            "acceleration score, and high fuel economy than a car with yard-average "
            f"values. The measurements supporting that judgment are "
            f"{'; '.join(comparisons)}."
        ),
    }
