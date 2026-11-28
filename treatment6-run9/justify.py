import ezr


def justify(train, car, verdict):
    """Explain the verdict supported by the car's measured goals."""
    goals = ("Lbs-", "Acc+", "Mpg+")
    reference = [row for row in train if row["car_id"] != car["car_id"]]

    if not reference:
        mpg = car["Mpg+"]
        decision = "accept" if mpg >= 30 else "reject"
        comparison = "meets" if decision == "accept" else "falls below"
        return {
            "verdict": decision,
            "features": ["Mpg+"],
            "reason": f"The car gets {mpg} MPG, which {comparison} the 30 MPG minimum.",
        }

    table = ezr.Tbl([goals, *([row[name] for name in goals] for row in reference)])
    evidence = []
    for column in table.y:
        name = column.txt
        value = car[name]
        average = ezr.mid(column)
        car_gap = abs(ezr.norm(column, value) - column.goal)
        average_gap = abs(ezr.norm(column, average) - column.goal)
        evidence.append((average_gap**2 - car_gap**2, name, value, average))

    difference = sum(score for score, _, _, _ in evidence)
    if abs(difference) <= 1e-12:
        return {
            "verdict": verdict,
            "features": [],
            "reason": (
                "The car ties the comparison cars' average profile overall "
                "when weight, acceleration, and fuel economy count equally."
            ),
        }

    decision = "accept" if difference > 0 else "reject"
    direction = 1 if decision == "accept" else -1
    supporting = sorted(
        (item for item in evidence if direction * item[0] > 0),
        key=lambda item: direction * item[0],
        reverse=True,
    )
    labels = {"Lbs-": "weight", "Acc+": "acceleration score", "Mpg+": "fuel economy"}
    details = []
    for _, name, value, average in supporting:
        comparison = "below" if value < average else "above"
        unit = {"Lbs-": " lb", "Mpg+": " MPG"}.get(name, "")
        details.append(
            f"{labels[name]} is {value}{unit}, {comparison} the "
            f"comparison-car average of {average:.4g}{unit}"
        )

    outcome = "better" if decision == "accept" else "worse"
    return {
        "verdict": decision,
        "features": [name for _, name, _, _ in supporting],
        "reason": (
            f"The car scores {outcome} overall than the average profile across "
            f"weight, acceleration, and fuel economy. "
            f"The values supporting that verdict are that {' and '.join(details)}."
        ),
    }
