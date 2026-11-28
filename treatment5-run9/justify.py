import ezr


def justify(train, car, verdict):
    """Explain a recommendation using the car's measured goals."""
    names = ["Lbs-", "Acc+", "Mpg+"]
    labels = ["Weight", "Acceleration rating", "Fuel economy"]
    units = [" lb", "", " mpg"]

    if not train:
        mpg = car["Mpg+"]
        meets_minimum = mpg >= 30
        comparison = "meets" if meets_minimum else "falls below"
        return {
            "verdict": "accept" if meets_minimum else "reject",
            "features": ["Mpg+"],
            "reason": f"Fuel economy of {mpg:g} mpg {comparison} the 30 mpg minimum.",
        }

    table = ezr.Tbl([names, *[[known[name] for name in names] for known in train]])
    evidence = []
    for col, label, unit in zip(table.y, labels, units):
        value = car[col.txt]
        average = ezr.mid(col)
        # Measure how much this goal changes the squared distance to ideal.
        gap = ezr.norm(col, value) - col.goal
        improvement = 0.25 - gap ** 2
        evidence.append((improvement, col.txt, label, unit, value, average))

    total = sum(item[0] for item in evidence)
    if abs(total) <= 1e-12:
        decision = verdict
    else:
        decision = "accept" if total > 0 else "reject"

    direction = 1 if decision == "accept" else -1
    supporting = sorted(
        (item for item in evidence if direction * item[0] > 1e-12),
        key=lambda item: -direction * item[0],
    )

    comparisons = [
        f"{label} is {value:g}{unit}, "
        f"{'below' if value < average else 'above'} "
        f"the comparison cars' average of {average:.6g}{unit}"
        for _, _, label, unit, value, average in supporting
    ]
    if abs(total) <= 1e-12:
        summary = "The car ties the comparison average on the combined goals."
    elif decision == "accept":
        summary = "Overall, the car scores better than the comparison average."
    else:
        summary = "Overall, the car scores worse than the comparison average."

    return {
        "verdict": decision,
        "features": [item[1] for item in supporting],
        "reason": " ".join([*(text + "." for text in comparisons), summary]),
    }
