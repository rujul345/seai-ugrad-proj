from statistics import median


def justify(train, car, verdict):
    """Explain a recommendation using the car's measured goal values."""
    mpg = car["Mpg+"]
    meets_minimum = mpg >= 30

    if verdict == "accept" and not meets_minimum:
        verdict = "reject"
    elif verdict == "reject" and meets_minimum:
        verdict = "accept"

    features = ["Mpg+"]
    if meets_minimum:
        reason = f"This car gets {mpg} MPG and meets the 30 MPG minimum."
    else:
        reason = f"This car gets {mpg} MPG, below the 30 MPG minimum."

    if train:
        weight = car["Lbs-"]
        typical_weight = median(reference["Lbs-"] for reference in train)
        if verdict == "accept" and weight < typical_weight:
            features.append("Lbs-")
            reason += f" It weighs {weight} lb, below the group median of {typical_weight} lb."
        elif verdict == "reject" and weight > typical_weight:
            features.append("Lbs-")
            reason += f" It weighs {weight} lb, above the group median of {typical_weight} lb."

        acceleration = car["Acc+"]
        typical_acceleration = median(reference["Acc+"] for reference in train)
        if verdict == "accept" and acceleration > typical_acceleration:
            features.append("Acc+")
            reason += (
                f" Its acceleration score is {acceleration}, above the group "
                f"median of {typical_acceleration}."
            )
        elif verdict == "reject" and acceleration < typical_acceleration:
            features.append("Acc+")
            reason += (
                f" Its acceleration score is {acceleration}, below the group "
                f"median of {typical_acceleration}."
            )

    return {"verdict": verdict, "features": features, "reason": reason}
