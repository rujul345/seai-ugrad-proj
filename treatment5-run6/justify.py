def justify(train, car, verdict):
    """Explain the verdict supported by the car's measured fuel economy."""
    mpg = car["Mpg+"]
    minimum_mpg = 30
    supported_verdict = "accept" if mpg >= minimum_mpg else "reject"

    if supported_verdict == "accept":
        reason = f"The car gets {mpg} MPG, which meets the {minimum_mpg} MPG minimum."
    else:
        reason = f"The car gets {mpg} MPG, which falls below the {minimum_mpg} MPG minimum."

    return {
        "verdict": supported_verdict,
        "features": ["Mpg+"],
        "reason": reason,
    }
