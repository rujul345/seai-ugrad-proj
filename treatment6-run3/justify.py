from blame import blame


def justify(train, car, verdict):
    """Explain the recommendation supported by the car's measured MPG."""
    mpg = car["Mpg+"]
    meets_target = mpg >= 30
    supported_verdict = "accept" if meets_target else "reject"
    comparison = "meets" if meets_target else "falls below"
    reason = f"This car gets {mpg} MPG, which {comparison} the 30 MPG target."

    if verdict != supported_verdict:
        reason = f"The measured fuel economy supports {supported_verdict}. {reason}"

    direction = "good" if meets_target else "poor"
    supporting_inputs = blame(train, car, direction)["features"]
    supporting_inputs = [name for name in supporting_inputs if car[name] is not None]
    if supporting_inputs:
        values = ", ".join(f"{name} = {car[name]}" for name in supporting_inputs)
        effect = "raised" if meets_target else "lowered"
        reason += f" These values also {effect} the model's MPG estimate: {values}."

    return {
        "verdict": supported_verdict,
        "features": ["Mpg+", *supporting_inputs],
        "reason": reason,
    }
