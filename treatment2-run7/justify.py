from statistics import median


def justify(train, car, verdict):
    """Explain an accept or reject verdict using the car's measured goals."""
    mpg = car["Mpg+"]
    cutoff = 30
    meets_cutoff = mpg >= cutoff

    if meets_cutoff != (verdict == "accept"):
        verdict = "accept" if meets_cutoff else "reject"

    features = ["Mpg+"]
    comparison = "meets" if meets_cutoff else "falls below"
    reasons = [f"This car gets {mpg:g} MPG, which {comparison} the {cutoff} MPG cutoff."]

    references = [known for known in train if known["car_id"] != car["car_id"]]
    if references:
        weight = car["Lbs-"]
        typical_weight = median(known["Lbs-"] for known in references)
        if (meets_cutoff and weight < typical_weight) or (
            not meets_cutoff and weight > typical_weight
        ):
            features.append("Lbs-")
            reasons.append(
                f"It weighs {weight:g} lb, compared with a median of "
                f"{typical_weight:g} lb among the reference cars."
            )

        acceleration = car["Acc+"]
        typical_acceleration = median(known["Acc+"] for known in references)
        if (meets_cutoff and acceleration > typical_acceleration) or (
            not meets_cutoff and acceleration < typical_acceleration
        ):
            features.append("Acc+")
            reasons.append(
                f"Its acceleration score is {acceleration:g}, compared with "
                f"a reference median of {typical_acceleration:g}."
            )

    return {"verdict": verdict, "features": features, "reason": " ".join(reasons)}
