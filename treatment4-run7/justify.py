from statistics import median


def justify(train, car, verdict):
    """Explain an accept or reject verdict using the car's measured goals."""
    if not train:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no training cars to compare against.",
        }

    goals = (
        ("Lbs-", "Weight", "lb", "lighter", "heavier"),
        ("Acc+", "Acceleration score", "", "higher", "lower"),
        ("Mpg+", "Fuel economy", "mpg", "higher", "lower"),
    )
    evidence = {"accept": [], "reject": []}
    for column, label, unit, favorable, unfavorable in goals:
        value = car[column]
        benchmark = median(reference[column] for reference in train)
        if value == benchmark:
            continue

        improves = value < benchmark if column.endswith("-") else value > benchmark
        side = "accept" if improves else "reject"
        comparison = favorable if improves else unfavorable
        suffix = f" {unit}" if unit else ""
        evidence[side].append(
            (
                column,
                f"{label} is {value}{suffix}, {comparison} than the "
                f"training median of {benchmark}{suffix}.",
            )
        )

    accepts = len(evidence["accept"])
    rejects = len(evidence["reject"])
    if accepts > rejects:
        verdict = "accept"
    elif rejects > accepts:
        verdict = "reject"

    features = []
    sentences = []
    for column, sentence in evidence[verdict]:
        features.append(column)
        sentences.append(sentence)

    if not sentences:
        sentences.append("All three goals match the training medians.")
    elif accepts == rejects:
        sentences.append("The goals are evenly split, so this is a close call.")

    return {"verdict": verdict, "features": features, "reason": " ".join(sentences)}
