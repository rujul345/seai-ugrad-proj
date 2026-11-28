from statistics import median

from blame import blame


def justify(train, car, verdict):
    """Explain a recommendation using measured goals and MPG model evidence."""
    mpg = car["Mpg+"]
    cutoff = 30
    supported_verdict = "accept" if mpg >= cutoff else "reject"
    accepting = supported_verdict == "accept"

    features = ["Mpg+"]
    comparison = "meets" if accepting else "falls below"
    reasons = [f"This car gets {mpg:g} mpg, which {comparison} the {cutoff}-mpg cutoff."]
    if verdict != supported_verdict:
        action = "recommend it" if accepting else "advise against it"
        reasons.append(f"On that basis, I would {action}.")

    if train:
        weight = car["Lbs-"]
        typical_weight = median(row["Lbs-"] for row in train)
        if (accepting and weight < typical_weight) or (
            not accepting and weight > typical_weight
        ):
            features.append("Lbs-")
            reasons.append(
                f"It weighs {weight:g} lb versus a training median of {typical_weight:g} lb."
            )

        acceleration = car["Acc+"]
        typical_acceleration = median(row["Acc+"] for row in train)
        if (accepting and acceleration > typical_acceleration) or (
            not accepting and acceleration < typical_acceleration
        ):
            features.append("Acc+")
            reasons.append(
                f"Its acceleration score is {acceleration:g} versus a training median "
                f"of {typical_acceleration:g}, with higher scores preferred."
            )

        direction = "good" if accepting else "poor"
        contributors = blame(train, car, direction)["features"]
        if contributors:
            column = contributors[0]
            labels = {
                "Clndrs": "cylinder count",
                "Volume": "engine size",
                "Model": "model year",
                "origin": "origin code",
            }
            features.append(column)
            movement = "raises" if accepting else "lowers"
            reasons.append(
                f"Its {labels[column]} of {car[column]} {movement} the model's MPG estimate."
            )

    return {
        "verdict": supported_verdict,
        "features": features,
        "reason": " ".join(reasons),
    }
