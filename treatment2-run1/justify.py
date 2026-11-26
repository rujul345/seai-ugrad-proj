from blame import blame
from flow import flow


def justify(train, car, verdict):
    """Explain the recommendation supported by the car's observed fuel economy."""
    mpg = car["Mpg+"]
    cutoff = 30
    supported = "accept" if mpg >= cutoff else "reject"
    features = ["Mpg+"]

    comparison = "meets" if supported == "accept" else "falls below"
    reason = f"This car gets {mpg} mpg, which {comparison} the {cutoff} mpg cutoff."
    if verdict != supported:
        reason += f" That supports a {supported} verdict."

    if train and flow(train, [car])["decisions"][0] == supported:
        direction = "good" if supported == "accept" else "poor"
        supporting_inputs = blame(train, car, direction)["features"]
        if supporting_inputs:
            column = supporting_inputs[0]
            features.append(column)
            movement = "higher" if supported == "accept" else "lower"
            reason += (
                f" Its {column} value of {car[column]} also gives a {movement} "
                "MPG estimate than the average from substituting other "
                "observed values for that same column."
            )

    return {"verdict": supported, "features": features, "reason": reason}
