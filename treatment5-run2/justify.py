import ezr


def justify(train, car, verdict):
    """Explain the verdict supported by the car's measured goals."""
    goals = ["Lbs-", "Acc+", "Mpg+"]
    labels = ["weight", "acceleration score", "fuel economy"]
    units = [" lb", "", " mpg"]
    values = [car[name] for name in goals]

    if not train:
        mpg = car["Mpg+"]
        meets_minimum = mpg >= 30
        comparison = "meets" if meets_minimum else "falls below"
        return {
            "verdict": "accept" if meets_minimum else "reject",
            "features": ["Mpg+"],
            "reason": f"The car's {mpg} mpg {comparison} the 30 mpg minimum.",
        }

    table = ezr.Tbl([goals] + [[row[name] for name in goals] for row in train])
    averages = [ezr.mid(column) for column in table.y]
    distance = ezr.ydist(table, values)
    average_distance = ezr.ydist(table, averages)

    if distance == average_distance:
        return {
            "verdict": verdict,
            "features": [],
            "reason": (
                "The car ties the training averages overall when weight, "
                "acceleration score, and fuel economy are weighed equally "
                "after scaling."
            ),
        }

    supported_verdict = "accept" if distance < average_distance else "reject"
    features = []
    details = []
    for column, value, average, label, unit in zip(
        table.y, values, averages, labels, units
    ):
        gap = abs(ezr.norm(column, value) - column.goal)
        average_gap = abs(ezr.norm(column, average) - column.goal)
        improvement = average_gap - gap
        supports = improvement if supported_verdict == "accept" else -improvement
        if supports > 0:
            features.append(column.txt)
            relation = "below" if value < average else "above"
            details.append(
                f"{label} is {value}{unit}, {relation} the training "
                f"average of about {average:.6g}{unit}"
            )

    comparison = "better" if supported_verdict == "accept" else "worse"
    return {
        "verdict": supported_verdict,
        "features": features,
        "reason": (
            f"The car scores {comparison} overall than the training averages "
            "when the three goals are weighed equally after scaling. "
            + ". ".join(detail.capitalize() for detail in details)
            + "."
        ),
    }
