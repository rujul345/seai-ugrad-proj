import ezr


def justify(train, car, verdict):
    """Explain a recommendation using the car's measured goals."""
    goals = ("Lbs-", "Acc+", "Mpg+")
    labels = ("weight (lb)", "acceleration score", "fuel economy (MPG)")
    values = [car[name] for name in goals]
    reference = [
        [row[name] for name in goals]
        for row in train
        if row["car_id"] != car["car_id"]
    ]

    if not reference:
        mpg = car["Mpg+"]
        return {
            "verdict": "accept" if mpg >= 30 else "reject",
            "features": ["Mpg+"],
            "reason": f"The car gets {mpg:g} MPG against a 30 MPG target.",
        }

    table = ezr.Tbl([list(goals), *reference])
    averages = [ezr.mid(column) for column in table.y]
    changes = [
        (ezr.norm(column, average) - column.goal) ** 2
        - (ezr.norm(column, value) - column.goal) ** 2
        for column, value, average in zip(table.y, values, averages)
    ]
    advantage = sum(changes)
    if abs(advantage) <= 1e-12:
        comparisons = ", ".join(
            f"{label} {value:g} vs. {average:.4g}"
            for label, value, average in zip(labels, values, averages)
        )
        return {
            "verdict": verdict,
            "features": [],
            "reason": (
                f"The car ties the yard benchmark overall ({comparisons}, "
                "with the car's value first). The requested verdict breaks the tie."
            ),
        }

    defended = "accept" if advantage > 0 else "reject"
    sign = 1 if defended == "accept" else -1
    supporting = sorted(
        (i for i, change in enumerate(changes) if sign * change > 0),
        key=lambda i: sign * changes[i],
        reverse=True,
    )
    comparisons = ", ".join(
        f"{labels[i]} {values[i]:g} vs. the yard average of {averages[i]:.4g}"
        for i in supporting
    )
    assessment = "closer to" if defended == "accept" else "farther from"
    return {
        "verdict": defended,
        "features": [goals[i] for i in supporting],
        "reason": (
            f"The car is {assessment} the ideal of low weight, high acceleration "
            f"and high MPG than the yard averages are. "
            f"Measurements supporting the decision include {comparisons}."
        ),
    }
