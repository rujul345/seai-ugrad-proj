from blame import blame
from flow import flow


def justify(train, car, verdict):
    """Explain the fuel-economy verdict supported by the training data."""
    minimum_mpg = 30
    supported_verdict = flow(train, [car], threshold=minimum_mpg)["decisions"][0]
    if verdict != supported_verdict:
        verdict = supported_verdict

    direction = "good" if verdict == "accept" else "poor"
    features = blame(train, car, direction)["features"]

    if not train:
        reason = "Without training cars, the estimate defaults to the 30 MPG minimum."
    elif verdict == "accept":
        reason = "The estimated fuel economy meets the 30 MPG minimum."
    else:
        reason = "The estimated fuel economy falls below the 30 MPG minimum."

    if features:
        labels = {
            "Volume": "engine size",
            "Model": "model year",
            "Clndrs": "cylinder count",
            "origin": "origin code",
        }
        values = ", ".join(f"{labels[column]} {car[column]}" for column in features)
        movement = "raise" if verdict == "accept" else "lower"
        reason += f" These values help {movement} the estimate: {values}."

    return {"verdict": verdict, "features": features, "reason": reason}
