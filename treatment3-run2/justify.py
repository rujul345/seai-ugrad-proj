from statistics import median


def justify(train, car, verdict):
    """Explain an accept or reject verdict using the car's measured goals."""
    goals = (
        ("Lbs-", "Weight", "lb", -1),
        ("Acc+", "Acceleration score", "", 1),
        ("Mpg+", "Fuel economy", "MPG", 1),
    )

    if not train:
        mpg = car["Mpg+"]
        decision = "accept" if mpg >= 30 else "reject"
        comparison = "meets" if decision == "accept" else "falls below"
        return {
            "verdict": decision,
            "features": ["Mpg+"],
            "reason": f"Fuel economy of {mpg} MPG {comparison} the 30 MPG target.",
        }

    evidence = []
    for name, label, unit, direction in goals:
        values = [row[name] for row in train]
        typical = median(values)
        low, high = min(values), max(values)
        actual = car[name]
        difference = actual - typical
        if difference == 0:
            continue

        # Keep an extreme result on one goal from overwhelming the others.
        span = high - low
        strength = min(abs(difference) / span, 1.0) if span else 1.0
        score = strength if direction * difference > 0 else -strength
        comparison = "above" if difference > 0 else "below"
        suffix = f" {unit}" if unit else ""
        detail = (
            f"{label} is {actual}{suffix}, {comparison} the comparison group "
            f"median of {typical}{suffix}"
        )
        evidence.append((score, name, detail))

    if not evidence:
        return {
            "verdict": verdict,
            "features": [],
            "reason": (
                "Weight, acceleration score, and fuel economy all match the "
                "comparison group medians, so these measurements give no "
                "particular reason to recommend or reject the car."
            ),
        }

    balance = sum(score for score, _, _ in evidence)
    if abs(balance) <= 1e-12:
        decision = verdict
    else:
        decision = "accept" if balance > 0 else "reject"

    supporting = sorted(
        (item for item in evidence if (item[0] > 0) == (decision == "accept")),
        key=lambda item: abs(item[0]),
        reverse=True,
    )
    reason = ". ".join(detail for _, _, detail in supporting) + "."
    if len(supporting) < len(evidence):
        tradeoffs = [detail for score, _, detail in evidence
                     if (score > 0) != (decision == "accept")]
        reason += " The trade-off is that " + " and ".join(
            detail[0].lower() + detail[1:] for detail in tradeoffs
        ) + "."

    return {
        "verdict": decision,
        "features": [name for _, name, _ in supporting],
        "reason": reason,
    }
