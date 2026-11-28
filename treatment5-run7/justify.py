import ezr


def justify(train, car, verdict):
    """Explain a recommendation using the car's measured goals."""
    if not train:
        return {
            "verdict": "reject",
            "features": [],
            "reason": "There are no comparison cars to support a recommendation.",
        }

    goals = ["Lbs-", "Acc+", "Mpg+"]
    labels = ["weight in pounds", "acceleration score", "fuel economy in MPG"]
    table = ezr.Tbl([goals] + [[example[name] for name in goals] for example in train])

    evidence = []
    for column, label in zip(table.y, labels):
        value = car[column.txt]
        average = ezr.mid(column)
        gap = abs(ezr.norm(column, value) - column.goal)
        # A goal at its training mean has a normalized gap of 0.5.
        improvement = 0.25 - gap * gap
        evidence.append((improvement, column.txt, label, value, average))

    total = sum(item[0] for item in evidence)
    if abs(total) <= 1e-12:
        return {
            "verdict": verdict,
            "features": [],
            "reason": (
                "Taken together, the car's weight, acceleration, and fuel economy "
                "tie the comparison benchmark, so there is no overall advantage "
                "or disadvantage."
            ),
        }

    verdict = "accept" if total > 0 else "reject"
    direction = 1 if verdict == "accept" else -1
    supporting = sorted(
        (item for item in evidence if direction * item[0] > 0),
        key=lambda item: -direction * item[0],
    )

    comparisons = []
    for _, _, label, value, average in supporting:
        relation = "below" if value < average else "above"
        average_text = f"{average:.6g}"
        if float(average_text) == value:
            average_text = str(average)
        comparisons.append(
            f"its {label} is {value}, {relation} the comparison average of {average_text}"
        )

    assessment = "better" if verdict == "accept" else "worse"
    return {
        "verdict": verdict,
        "features": [item[1] for item in supporting],
        "reason": (
            f"With weight, acceleration, and fuel economy weighted equally after "
            f"scaling, this car scores {assessment} than the comparison benchmark. "
            f"The measurements supporting that verdict are as follows. "
            f"{'. '.join(comparisons).capitalize()}."
        ),
    }
