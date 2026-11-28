import ezr


def justify(train, car, verdict):
    """Explain the verdict supported by the car's measured goals."""
    goals = ("Lbs-", "Acc+", "Mpg+")
    labels = {"Lbs-": "weight", "Acc+": "acceleration score", "Mpg+": "fuel economy"}
    reference = [row for row in train if row["car_id"] != car["car_id"]]
    if not reference:
        reference = train

    if not reference:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no training cars to compare these measurements with.",
        }

    table = ezr.Tbl([list(goals)] + [[row[name] for name in goals] for row in reference])
    evidence = []
    for column in table.y:
        name = column.txt
        value = car[name]
        average = ezr.mid(column)
        if column.sd == 0 and value == average:
            continue
        gap = abs(ezr.norm(column, value) - column.goal)
        # A car at the training mean on each goal has a squared gap of 0.25.
        evidence.append((0.25 - gap ** 2, name, value, average))

    balance = sum(item[0] for item in evidence)
    if balance > 1e-12:
        verdict = "accept"
    elif balance < -1e-12:
        verdict = "reject"

    sign = 1 if verdict == "accept" else -1
    supporting = sorted(
        (item for item in evidence if sign * item[0] > 1e-12),
        key=lambda item: abs(item[0]),
        reverse=True,
    )
    if not supporting:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "The car's weight, acceleration score and fuel economy match the training averages.",
        }

    comparisons = []
    for _, name, value, average in supporting:
        direction = "below" if value < average else "above"
        comparisons.append(
            f"{labels[name]} is {value}, {direction} the training average of {average:.6g}"
        )

    if abs(balance) <= 1e-12:
        reason = "The three goals balance overall. In favor of this verdict, "
    elif verdict == "accept":
        reason = "On balance, this car scores better than a car at the training averages. In particular, "
    else:
        reason = "On balance, this car scores worse than a car at the training averages. In particular, "

    return {
        "verdict": verdict,
        "features": [name for _, name, _, _ in supporting],
        "reason": reason + " and ".join(comparisons) + ".",
    }
