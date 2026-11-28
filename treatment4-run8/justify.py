from blame import blame


def justify(train, car, verdict):
    """Explain the verdict supported by the car's measured fuel economy."""
    mpg = car["Mpg+"]
    minimum_mpg = 30
    supported_verdict = "accept" if mpg >= minimum_mpg else "reject"
    if verdict != supported_verdict:
        verdict = supported_verdict

    features = ["Mpg+"]
    if verdict == "accept":
        reason = f"This car gets {mpg} MPG, which meets the {minimum_mpg} MPG minimum."
        direction = "good"
        effect = "raise"
    else:
        reason = f"This car gets {mpg} MPG, which falls below the {minimum_mpg} MPG minimum."
        direction = "bad"
        effect = "lower"

    labels = {
        "Clndrs": "cylinder count",
        "Volume": "engine size",
        "Model": "model year",
        "origin": "origin code",
    }
    supporting_features = blame(train, car, direction)["features"][:2]
    if supporting_features:
        features.extend(supporting_features)
        details = " and ".join(
            f"its {labels[name]} of {car[name]}" for name in supporting_features
        )
        reason += f" In the model, {details} help {effect} its predicted MPG."

    return {"verdict": verdict, "features": features, "reason": reason}
