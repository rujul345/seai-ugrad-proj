from blame import blame


def justify(train, car, verdict):
    """Explain whether the car meets the yard's 30 MPG minimum."""
    mpg = car["Mpg+"]
    meets_minimum = mpg >= 30
    defensible_verdict = "accept" if meets_minimum else "reject"
    if verdict != defensible_verdict:
        verdict = defensible_verdict

    comparison = "meets" if meets_minimum else "falls below"
    reason = f"The car gets {mpg} MPG, which {comparison} the 30 MPG minimum."
    features = ["Mpg+"]

    direction = "good" if meets_minimum else "poor"
    supporting = blame(train, car, direction)["features"][:2]
    if supporting:
        descriptions = {
            "Clndrs": f"{car['Clndrs']} cylinders",
            "Volume": f"engine size {car['Volume']}",
            "Model": f"model year {car['Model']}",
            "origin": f"origin code {car['origin']}",
        }
        details = " and ".join(descriptions[name] for name in supporting)
        effect = "higher" if meets_minimum else "lower"
        reason += (
            f" Compared with the training cars, the model links "
            f"{details} to {effect} predicted MPG."
        )
        features.extend(supporting)

    return {"verdict": verdict, "features": features, "reason": reason}
