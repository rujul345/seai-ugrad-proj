from statistics import median

from blame import blame


def justify(train, car, verdict):
    """Explain an accept or reject verdict using the car's observed values."""
    goals = (
        ("Lbs-", "weight", "lb", "lower", "higher"),
        ("Acc+", "acceleration score", "", "higher", "lower"),
        ("Mpg+", "fuel economy", "mpg", "higher", "lower"),
    )
    evidence = {"accept": [], "reject": []}

    for column, label, unit, favorable, unfavorable in goals:
        if train:
            benchmark = median(row[column] for row in train)
            reference = "the training median"
        elif column == "Mpg+":
            benchmark = 30
            reference = "the recommendation cutoff"
        else:
            continue

        value = car[column]
        if value == benchmark:
            continue

        comparison = "higher" if value > benchmark else "lower"
        supported = "accept" if comparison == favorable else "reject"
        suffix = f" {unit}" if unit else ""
        detail = (
            f"Its {label} is {value:g}{suffix}, "
            f"{comparison} than {reference} of {benchmark:g}{suffix}."
        )
        evidence[supported].append((column, detail))

    if len(evidence["accept"]) > len(evidence["reject"]):
        defended = "accept"
    elif len(evidence["reject"]) > len(evidence["accept"]):
        defended = "reject"
    else:
        defended = verdict

    supporting = evidence[defended]
    features = [column for column, _ in supporting]
    reasons = [detail for _, detail in supporting]

    if train and "Mpg+" in features:
        direction = "good" if defended == "accept" else "bad"
        ranked = blame(train, car, direction)["features"]
        if ranked:
            column = ranked[0]
            features.append(column)
            effect = "raises" if defended == "accept" else "lowers"
            reasons.append(
                f"The fuel economy model estimates that {column}={car[column]} "
                f"{effect} predicted MPG relative to the training examples."
            )

    if not reasons:
        reasons.append(
            "The available benchmarks give no advantage to either verdict."
        )

    return {"verdict": defended, "features": features, "reason": " ".join(reasons)}
