from statistics import median


def justify(train, car, verdict):
    """Explain the recommendation using the car's measured goals."""
    mpg = car["Mpg+"]
    cutoff = 30
    if mpg >= cutoff:
        defended = "accept"
        comparison = "meets"
    else:
        defended = "reject"
        comparison = "falls below"

    features = ["Mpg+"]
    reasons = [
        f"This car gets {mpg:g} MPG, which {comparison} "
        f"the {cutoff} MPG fuel-economy requirement."
    ]

    peers = [example for example in train if example["car_id"] != car["car_id"]]
    if peers:
        weight = car["Lbs-"]
        typical_weight = median(example["Lbs-"] for example in peers)
        if defended == "accept" and weight < typical_weight:
            features.append("Lbs-")
            reasons.append(
                f"At {weight:g} lb, it is lighter than the training median "
                f"of {typical_weight:g} lb."
            )
        elif defended == "reject" and weight > typical_weight:
            features.append("Lbs-")
            reasons.append(
                f"At {weight:g} lb, it is heavier than the training median "
                f"of {typical_weight:g} lb."
            )

        acceleration = car["Acc+"]
        typical_acceleration = median(example["Acc+"] for example in peers)
        if defended == "accept" and acceleration > typical_acceleration:
            features.append("Acc+")
            reasons.append(
                f"Its acceleration score of {acceleration:g} is above "
                f"the training median of {typical_acceleration:g}."
            )
        elif defended == "reject" and acceleration < typical_acceleration:
            features.append("Acc+")
            reasons.append(
                f"Its acceleration score of {acceleration:g} is below "
                f"the training median of {typical_acceleration:g}."
            )

    return {
        "verdict": verdict if verdict == defended else defended,
        "features": features,
        "reason": " ".join(reasons),
    }
