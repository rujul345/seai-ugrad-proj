import ezr


def justify(train, car, verdict):
    """Explain a recommendation using the car's measured goals."""
    goals = ("Lbs-", "Acc+", "Mpg+")
    labels = ("weight", "acceleration score", "fuel economy")
    units = (" lb", "", " MPG")

    if not train:
        return {
            "verdict": "reject",
            "features": [],
            "reason": "I would hold off because there are no training cars to compare it with.",
        }

    table = ezr.Tbl([list(goals), *([row[name] for name in goals] for row in train)])
    evidence = []
    for col, name, label, unit in zip(table.y, goals, labels, units):
        value = car[name]
        average = ezr.mid(col)
        car_gap = abs(ezr.norm(col, value) - col.goal)
        average_gap = abs(ezr.norm(col, average) - col.goal)
        advantage = average_gap ** 2 - car_gap ** 2
        evidence.append((advantage, name, label, unit, value, average))

    balance = sum(item[0] for item in evidence)
    if abs(balance) <= 1e-12:
        return {
            "verdict": verdict,
            "features": [],
            "reason": (
                "Compared with the training averages, the three goals give "
                "no clear overall edge for or against this car."
            ),
        }

    defended = "accept" if balance > 0 else "reject"
    direction = 1 if defended == "accept" else -1
    supporting = sorted(
        (item for item in evidence if direction * item[0] > 0),
        key=lambda item: abs(item[0]),
        reverse=True,
    )
    comparisons = []
    for _, _, label, unit, value, average in supporting:
        relation = "below" if value < average else "above"
        comparisons.append(f"{label} {value}{unit} ({relation} the {average:.6g}{unit} average)")

    action = "recommend" if defended == "accept" else "pass on"
    return {
        "verdict": defended,
        "features": [item[1] for item in supporting],
        "reason": f"I would {action} this car based on " + "; ".join(comparisons) + ".",
    }
