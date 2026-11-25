from statistics import median


def justify(train, car, verdict):
    """Explain the verdict using the car's measured fuel economy and goals."""
    mpg = car["Mpg+"]
    meets_requirement = mpg >= 30
    if (verdict == "accept") != meets_requirement:
        verdict = "accept" if meets_requirement else "reject"

    features = ["Mpg+"]
    if verdict == "accept":
        reason = f"At {mpg} MPG, this car meets the 30 MPG requirement."
    else:
        reason = f"At {mpg} MPG, this car falls below the 30 MPG requirement."

    if train:
        weight = car["Lbs-"]
        typical_weight = median(example["Lbs-"] for example in train)
        if verdict == "accept" and weight < typical_weight:
            features.append("Lbs-")
            reason += f" It weighs {weight} lb, below the yard median of {typical_weight} lb."
        elif verdict == "reject" and weight > typical_weight:
            features.append("Lbs-")
            reason += f" It weighs {weight} lb, above the yard median of {typical_weight} lb."

        acceleration = car["Acc+"]
        typical_acceleration = median(example["Acc+"] for example in train)
        if verdict == "accept" and acceleration > typical_acceleration:
            features.append("Acc+")
            reason += (
                f" Its acceleration rating of {acceleration} is above"
                f" the yard median of {typical_acceleration}."
            )
        elif verdict == "reject" and acceleration < typical_acceleration:
            features.append("Acc+")
            reason += (
                f" Its acceleration rating of {acceleration} is below"
                f" the yard median of {typical_acceleration}."
            )

    return {"verdict": verdict, "features": features, "reason": reason}
