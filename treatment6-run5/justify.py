import ezr


def justify(train, car, verdict):
    """Explain a verdict using the car's known goals and training averages."""
    goals = ("Lbs-", "Acc+", "Mpg+")
    if not train:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no comparison cars to support a verdict.",
        }

    rows = [[reference[name] for name in goals] for reference in train]
    table = ezr.Tbl([list(goals), *rows])
    values = [car[name] for name in goals]
    averages = [ezr.mid(column) for column in table.y]
    distance = ezr.ydist(table, values)
    benchmark = ezr.ydist(table, averages)

    if abs(distance - benchmark) <= 1e-12:
        return {
            "verdict": verdict,
            "features": [],
            "reason": (
                "The car ties the training averages on the combined score "
                "for weight, acceleration, and fuel economy."
            ),
        }

    defended = "accept" if distance < benchmark else "reject"
    labels = ("weight", "acceleration score", "fuel economy")
    evidence = []
    for column, value, average, label in zip(table.y, values, averages, labels):
        average_gap = ezr.norm(column, average) - column.goal
        car_gap = ezr.norm(column, value) - column.goal
        improvement = average_gap ** 2 - car_gap ** 2
        support = improvement if defended == "accept" else -improvement
        if support > 0:
            comparison = "below" if value < average else "above"
            evidence.append(
                (
                    support,
                    column.txt,
                    f"{label} is {value:g}, {comparison} the "
                    f"training average of {average:.6g}",
                )
            )

    evidence.sort(key=lambda item: item[0], reverse=True)
    summary = "Recommend this car" if defended == "accept" else "Reject this car"
    clauses = [item[2] for item in evidence]
    details = clauses[0] if len(clauses) == 1 else (
        ", ".join(clauses[:-1]) + f", and {clauses[-1]}"
    )
    comparison = "better" if defended == "accept" else "worse"
    return {
        "verdict": defended,
        "features": [item[1] for item in evidence],
        "reason": (
            f"{summary}. It scores {comparison} overall than a car with "
            f"average goal values. Its {details}."
        ),
    }
