import ezr


def justify(train, car, verdict):
    """Explain whether the car's measured goals support recommending it."""
    goals = ["Lbs-", "Acc+", "Mpg+"]
    labels = ["weight", "acceleration", "fuel economy"]
    if not train:
        return {
            "verdict": "reject",
            "features": [],
            "reason": "There are no comparison cars to support a recommendation.",
        }

    table = ezr.Tbl([goals, *[[other[name] for name in goals] for other in train]])
    comparisons = []
    for col, label in zip(table.y, labels):
        value = car[col.txt]
        average = ezr.mid(col)
        baseline_gap = abs(ezr.norm(col, average) - col.goal)
        car_gap = abs(ezr.norm(col, value) - col.goal)
        # Squared gaps add up to the squared goal distance times the goal count.
        contribution = baseline_gap ** 2 - car_gap ** 2
        comparisons.append((contribution, col.txt, label, value, average))

    balance = sum(item[0] for item in comparisons)
    if balance > 0:
        decision = "accept"
    elif balance < 0:
        decision = "reject"
    elif any(item[0] != 0 for item in comparisons):
        decision = verdict
    else:
        return {
            "verdict": "reject",
            "features": [],
            "reason": "The car shows no advantage over the comparison averages.",
        }

    direction = 1 if decision == "accept" else -1
    supporting = sorted(
        (item for item in comparisons if direction * item[0] > 0),
        key=lambda item: -abs(item[0]),
    )
    details = []
    for _, _, label, value, average in supporting:
        relation = "below" if value < average else "above"
        details.append(f"{label} is {value}, {relation} the average of {average:.6g}")

    if len(details) > 1:
        evidence = "; ".join(details[:-1]) + "; and " + details[-1]
    else:
        evidence = details[0]

    if balance == 0:
        summary = "The three goals balance out overall."
    elif decision == "accept":
        summary = "Across the three goals, the car comes out ahead overall."
    else:
        summary = "Across the three goals, the car falls behind overall."

    return {
        "verdict": decision,
        "features": [name for _, name, _, _, _ in supporting],
        "reason": f"{evidence[0].upper()}{evidence[1:]}. {summary}",
    }
