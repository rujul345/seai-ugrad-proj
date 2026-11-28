from statistics import median


def justify(train, car, verdict):
    """Explain the verdict supported by the car's measured fuel economy."""
    if verdict not in ("accept", "reject"):
        raise ValueError("verdict must be 'accept' or 'reject'")

    mpg = car["Mpg+"]
    meets_minimum = mpg >= 30
    defended_verdict = "accept" if meets_minimum else "reject"
    features = ["Mpg+"]

    comparison = "meets" if meets_minimum else "falls short of"
    reasons = [f"{mpg} MPG {comparison} the 30 MPG minimum."]

    if train:
        weight = car["Lbs-"]
        typical_weight = median(row["Lbs-"] for row in train)
        if meets_minimum and weight < typical_weight:
            features.append("Lbs-")
            reasons.append(f"It weighs {weight} lb, below the lot median of {typical_weight} lb.")
        elif not meets_minimum and weight > typical_weight:
            features.append("Lbs-")
            reasons.append(f"It weighs {weight} lb, above the lot median of {typical_weight} lb.")

        acceleration = car["Acc+"]
        typical_acceleration = median(row["Acc+"] for row in train)
        if meets_minimum and acceleration > typical_acceleration:
            features.append("Acc+")
            reasons.append(
                f"Its acceleration score of {acceleration} is above the lot median "
                f"of {typical_acceleration}."
            )
        elif not meets_minimum and acceleration < typical_acceleration:
            features.append("Acc+")
            reasons.append(
                f"Its acceleration score of {acceleration} is below the lot median "
                f"of {typical_acceleration}."
            )

    return {
        "verdict": defended_verdict,
        "features": features,
        "reason": " ".join(reasons),
    }
