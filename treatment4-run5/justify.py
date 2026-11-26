from statistics import median


def justify(train, car, verdict):
    """Explain a defensible verdict using the car's measured goals."""
    goals = (
        ("Lbs-", "weight", "lower", -1),
        ("Acc+", "acceleration score", "higher", 1),
        ("Mpg+", "fuel economy", "higher", 1),
    )

    evidence = []
    if train:
        for column, label, preferred, direction in goals:
            values = [reference[column] for reference in train]
            benchmark = median(values)
            value = car[column]
            difference = direction * (value - benchmark)
            if difference == 0:
                continue

            span = max(values) - min(values)
            # Scale the goals independently so their units do not set their weight.
            score = difference / max(span, abs(difference))
            comparison = preferred if difference > 0 else (
                "higher" if preferred == "lower" else "lower"
            )
            detail = f"Its {label} is {value}, {comparison} than the yard median of {benchmark}."
            evidence.append((score, column, detail))

    if not evidence:
        reason = (
            "Its weight, acceleration score, and fuel economy all match the yard medians."
            if train
            else "There are no yard records to compare with this car's measurements."
        )
        return {"verdict": verdict, "features": [], "reason": reason}

    support = {
        "accept": [item for item in evidence if item[0] > 0],
        "reject": [item for item in evidence if item[0] < 0],
    }
    if not support[verdict]:
        verdict = "reject" if verdict == "accept" else "accept"

    ranked = sorted(support[verdict], key=lambda item: abs(item[0]), reverse=True)
    return {
        "verdict": verdict,
        "features": [column for _, column, _ in ranked],
        "reason": " ".join(detail for _, _, detail in ranked),
    }
