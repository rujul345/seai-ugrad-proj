import ezr


def justify(train, car, verdict):
    """Explain a verdict using the car's measured goals."""
    goals = ("Lbs-", "Acc+", "Mpg+")
    if not train:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no training cars to compare this car with.",
        }

    table = ezr.Tbl([list(goals), *[[example[name] for name in goals]
                                  for example in train]])
    row = [car[name] for name in goals]
    averages = [ezr.mid(column) for column in table.y]
    score = ezr.ydist(table, row)
    baseline = ezr.ydist(table, averages)

    if abs(score - baseline) <= 1e-12:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "Weight, acceleration and fuel economy together tie the training averages, so neither verdict has stronger overall support.",
        }

    defended = "accept" if score < baseline else "reject"
    accepting = defended == "accept"
    labels = ("Weight (lb)", "Acceleration score", "Fuel economy (mpg)")
    features = []
    evidence = []

    for column, label, value, average in zip(table.y, labels, row, averages):
        if value == average:
            continue
        higher = value > average
        favorable = higher == bool(column.goal)
        if favorable == accepting:
            features.append(column.txt)
            comparison = "above" if higher else "below"
            evidence.append(
                f"{label} is {value}, {comparison} the training average of {average:.6g}."
            )

    overall = "better" if accepting else "worse"
    reason = " ".join([
        *evidence,
        f"On balance, the three measures score {overall} than the training averages.",
    ])
    return {"verdict": defended, "features": features, "reason": reason}
