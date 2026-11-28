from statistics import median


def justify(train, car, verdict):
    """Explain an accept or reject decision using the car's measured goals."""
    mpg = car["Mpg+"]
    meets_minimum = mpg >= 30
    supported_verdict = "accept" if meets_minimum else "reject"
    features = ["Mpg+"]

    if meets_minimum:
        reasons = [f"It gets {mpg:g} MPG, meeting the 30 MPG minimum."]
    else:
        reasons = [f"It gets {mpg:g} MPG, below the 30 MPG minimum."]

    if train:
        weight = car["Lbs-"]
        typical_weight = median(reference["Lbs-"] for reference in train)
        if (meets_minimum and weight < typical_weight) or (
            not meets_minimum and weight > typical_weight
        ):
            features.append("Lbs-")
            comparison = "below" if meets_minimum else "above"
            reasons.append(
                f"It weighs {weight:g} lb, {comparison} the "
                f"reference median of {typical_weight:g} lb."
            )

        acceleration = car["Acc+"]
        typical_acceleration = median(reference["Acc+"] for reference in train)
        if (meets_minimum and acceleration > typical_acceleration) or (
            not meets_minimum and acceleration < typical_acceleration
        ):
            features.append("Acc+")
            comparison = "above" if meets_minimum else "below"
            reasons.append(
                f"Its acceleration score of {acceleration:g} is {comparison} "
                f"the reference median of {typical_acceleration:g}."
            )

    return {
        "verdict": supported_verdict,
        "features": features,
        "reason": " ".join(reasons),
    }
