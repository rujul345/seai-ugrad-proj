from statistics import median

from blame import blame


def justify(train, car, verdict):
    """Explain the recommendation using the car's measured fuel economy."""
    mpg = car["Mpg+"]
    meets_requirement = mpg >= 30
    supported_verdict = "accept" if meets_requirement else "reject"
    features = ["Mpg+"]

    if meets_requirement:
        reason = f"This car gets {mpg:g} MPG, meeting the 30 MPG requirement."
    else:
        reason = f"This car gets {mpg:g} MPG, below the 30 MPG requirement."

    other_cars = [row for row in train if row["car_id"] != car["car_id"]]
    if other_cars:
        weight = car["Lbs-"]
        typical_weight = median(row["Lbs-"] for row in other_cars)
        if meets_requirement and weight < typical_weight:
            features.append("Lbs-")
            reason += (
                f" It weighs {weight:g} lb, below the comparison median"
                f" of {typical_weight:g} lb."
            )
        elif not meets_requirement and weight > typical_weight:
            features.append("Lbs-")
            reason += (
                f" It weighs {weight:g} lb, above the comparison median"
                f" of {typical_weight:g} lb."
            )

        if len(features) == 1:
            direction = "good" if meets_requirement else "poor"
            factors = blame(other_cars, car, direction)["features"]
            if factors:
                name = factors[0]
                descriptions = {
                    "Clndrs": f"its {car['Clndrs']:g} cylinders",
                    "Volume": f"its engine displacement of {car['Volume']:g}",
                    "Model": f"its model year of {car['Model']:g}",
                    "origin": f"its origin code of {car['origin']}",
                }
                change = "up" if meets_requirement else "down"
                features.append(name)
                reason += (
                    f" The fuel economy model also estimates that"
                    f" {descriptions[name]} pushes its MPG estimate {change}."
                )

    return {
        "verdict": verdict if verdict == supported_verdict else supported_verdict,
        "features": features,
        "reason": reason,
    }
