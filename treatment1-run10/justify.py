from math import fsum
from statistics import median


def justify(train, car, verdict):
    """Explain the verdict supported by the car's measured goals."""
    if not train:
        mpg = car["Mpg+"]
        return {
            "verdict": "accept" if mpg >= 30 else "reject",
            "features": ["Mpg+"],
            "reason": (
                f"The car gets {mpg:g} MPG, which "
                f"{'meets' if mpg >= 30 else 'falls below'} the 30 MPG benchmark."
            ),
        }

    evidence = []
    for column, label, direction in (
        ("Lbs-", "Weight", -1),
        ("Acc+", "Acceleration score", 1),
        ("Mpg+", "Fuel economy (MPG)", 1),
    ):
        values = [other[column] for other in train]
        typical = median(values)
        span = max(values) - min(values)
        value = car[column]
        if value == typical:
            continue

        # Use a one-unit scale if the comparison cars all have the same value.
        score = direction * (value - typical) / (span or 1)
        comparison = "below" if value < typical else "above"
        description = (
            f"{label} is {value:g}, {comparison} the yard median of {typical:g}."
        )
        evidence.append((score, column, description))

    balance = fsum(score for score, _, _ in evidence)
    if abs(balance) <= 1e-12:
        reason = "Weight, acceleration and MPG all match the yard medians."
        if evidence:
            reason = (
                "The advantages and drawbacks balance after scaling by the "
                "yard's ranges. "
                + " ".join(description for _, _, description in evidence)
            )
        return {"verdict": verdict, "features": [], "reason": reason}

    defended = "accept" if balance > 0 else "reject"
    direction = 1 if defended == "accept" else -1
    supporting = sorted(
        (item for item in evidence if item[0] * direction > 0),
        key=lambda item: -abs(item[0]),
    )
    reasons = [description for _, _, description in supporting]
    if len(supporting) < len(evidence):
        if defended == "accept":
            reasons.append("These advantages outweigh the drawbacks on the yard's scales.")
        else:
            reasons.append("These drawbacks outweigh the advantages on the yard's scales.")

    return {
        "verdict": defended,
        "features": [column for _, column, _ in supporting],
        "reason": " ".join(reasons),
    }
