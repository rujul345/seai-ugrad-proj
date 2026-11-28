import ezr


def justify(train, car, verdict):
    """Explain the verdict supported by the car's measured goals."""
    goals = (
        ("Lbs-", "weight", "lb"),
        ("Acc+", "acceleration score", ""),
        ("Mpg+", "fuel economy", "mpg"),
    )
    reference = [row for row in train if row["car_id"] != car["car_id"]]

    if not reference:
        mpg = car["Mpg+"]
        defended = "accept" if mpg >= 30 else "reject"
        comparison = "meets" if defended == "accept" else "falls below"
        return {
            "verdict": defended,
            "features": ["Mpg+"],
            "reason": f"Its fuel economy of {mpg:g} mpg {comparison} the 30 mpg cutoff.",
        }

    evidence = []
    for name, label, unit in goals:
        column = ezr.adds((row[name] for row in reference), ezr.Num(name))
        value = car[name]
        gap = abs(ezr.norm(column, value) - column.goal)
        # The reference mean has a normalized value of 0.5 on every goal.
        evidence.append((0.25 - gap * gap, name, label, unit, value, column.mu))

    balance = sum(item[0] for item in evidence)
    defended = verdict if abs(balance) <= 1e-12 else (
        "accept" if balance > 0 else "reject"
    )
    sign = 1 if defended == "accept" else -1
    supporting = sorted(
        (item for item in evidence if sign * item[0] > 0),
        key=lambda item: sign * item[0],
        reverse=True,
    )

    comparisons = []
    for _, _, label, unit, value, average in supporting:
        suffix = f" {unit}" if unit else ""
        comparison = "below" if value < average else "above"
        comparisons.append(
            f"{label} is {value:g}{suffix} ({comparison} the yard average "
            f"of {average:.6g}{suffix})"
        )

    if not comparisons:
        reason = "Its weight, acceleration score, and fuel economy match the yard averages."
    else:
        reason = f"Its {'; '.join(comparisons)}."
        if len(supporting) < len(goals) and any(
            sign * item[0] < 0 for item in evidence
        ):
            if abs(balance) <= 1e-12:
                reason += " The three measures balance out overall."
            else:
                reason += " These differences carry more weight in the overall score."

    return {
        "verdict": defended,
        "features": [item[1] for item in supporting],
        "reason": reason,
    }
