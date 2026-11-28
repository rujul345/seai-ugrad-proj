from blame import blame


def justify(train, car, verdict):
    """Explain an accept or reject verdict using the car's measured values."""
    mpg = car["Mpg+"]
    threshold = 30
    measured_verdict = "accept" if mpg >= threshold else "reject"
    defended_verdict = verdict if verdict == measured_verdict else measured_verdict
    meets_target = defended_verdict == "accept"

    comparison = "meets" if meets_target else "falls short of"
    reason = f"This car gets {mpg} MPG, which {comparison} the {threshold} MPG target."

    direction = "good" if meets_target else "bad"
    supporting = blame(train, car, direction)["features"][:2]
    labels = {
        "Clndrs": "cylinder count",
        "Volume": "engine size",
        "Model": "model year",
        "origin": "origin code",
    }
    if supporting:
        values = " and ".join(
            f"{labels[name]} of {car[name]}" for name in supporting
        )
        effect = "higher" if meets_target else "lower"
        reason += (
            f" The model associates {values} with {effect} predicted MPG "
            "when it compares each value with alternatives from the yard."
        )

    return {
        "verdict": defended_verdict,
        "features": ["Mpg+", *supporting],
        "reason": reason,
    }
