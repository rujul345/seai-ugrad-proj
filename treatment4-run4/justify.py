from blame import blame


def justify(train, car, verdict):
    """Explain whether the car meets the buyer's 30 MPG minimum."""
    mpg = car["Mpg+"]
    minimum_mpg = 30
    meets_minimum = mpg >= minimum_mpg

    if (verdict == "accept") != meets_minimum:
        verdict = "accept" if meets_minimum else "reject"

    comparison = "meets" if meets_minimum else "falls below"
    reason = f"This car gets {mpg:g} MPG, which {comparison} the 30 MPG minimum."
    features = ["Mpg+"]

    direction = "good" if meets_minimum else "bad"
    ranked = blame(train, car, direction)["features"]
    if ranked:
        feature = ranked[0]
        labels = {
            "Clndrs": "cylinder count",
            "Volume": "engine size",
            "Model": "model year",
            "origin": "origin code",
        }
        effect = "raised" if meets_minimum else "lowered"
        reason += (
            f" In the model trained on the comparison cars, its "
            f"{labels[feature]} of {car[feature]:g} {effect} its estimated MPG."
        )
        features.append(feature)

    return {"verdict": verdict, "features": features, "reason": reason}
