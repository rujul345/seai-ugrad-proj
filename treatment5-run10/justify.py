def justify(train, car, verdict):
    """Explain whether the car's measured MPG meets the buyer's minimum."""
    mpg = car["Mpg+"]
    minimum = 30
    supported_verdict = "accept" if mpg >= minimum else "reject"

    if supported_verdict == "accept":
        reason = f"This car gets {mpg} MPG, which meets the {minimum} MPG minimum."
    else:
        reason = f"This car gets {mpg} MPG, which falls below the {minimum} MPG minimum."

    return {"verdict": supported_verdict, "features": ["Mpg+"], "reason": reason}
