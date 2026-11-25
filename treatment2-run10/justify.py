from blame import blame
from flow import flow


def justify(train, car, verdict):
    """Explain a recommendation against the yard's 30 MPG requirement."""
    mpg = car["Mpg+"]
    supported_verdict = "accept" if mpg >= 30 else "reject"
    if verdict != supported_verdict:
        verdict = supported_verdict

    features = ["Mpg+"]
    if verdict == "accept":
        reason = f"This car gets {mpg} MPG, meeting the 30 MPG requirement."
        direction = "good"
        estimate_direction = "higher"
    else:
        reason = f"This car gets {mpg} MPG, below the 30 MPG requirement."
        direction = "poor"
        estimate_direction = "lower"

    reference = [example for example in train if example["car_id"] != car["car_id"]]
    if reference and flow(reference, [car])["decisions"][0] == verdict:
        supporting = blame(reference, car, direction)["features"][:2]
        if supporting:
            features.extend(supporting)
            names = {
                "Volume": "engine size",
                "Model": "model year",
                "Clndrs": "cylinder count",
                "origin": "origin code",
            }
            values = " and ".join(
                f"{names[feature]} ({car[feature]})" for feature in supporting
            )
            reason += f" Its {values} also help explain a {estimate_direction} MPG estimate."

    return {"verdict": verdict, "features": features, "reason": reason}
