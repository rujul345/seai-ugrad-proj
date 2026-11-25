from statistics import median


def justify(train, car, verdict):
    """Explain a verdict using the car's measured MPG and supporting goals."""
    mpg = car["Mpg+"]
    meets_requirement = mpg >= 30
    requested_is_supported = (verdict == "accept") == meets_requirement
    if requested_is_supported:
        defended_verdict = verdict
    else:
        defended_verdict = "accept" if meets_requirement else "reject"

    features = ["Mpg+"]
    if meets_requirement:
        reason = f"This car gets {mpg} MPG, which meets the 30 MPG requirement."
    else:
        reason = f"This car gets {mpg} MPG, which falls short of the 30 MPG requirement."

    peers = [other for other in train if other["car_id"] != car["car_id"]]
    if peers:
        for column, label, unit, prefer_higher in (
            ("Lbs-", "weight", " lb", False),
            ("Acc+", "acceleration score", "", True),
        ):
            value = car[column]
            typical = median(other[column] for other in peers)
            if value == typical:
                continue

            higher = value > typical
            if (higher == prefer_higher) == meets_requirement:
                features.append(column)
                comparison = "above" if higher else "below"
                reason += (
                    f" Its {label} of {value}{unit} is {comparison} "
                    f"the median of {typical}{unit} for the other training cars."
                )

    return {"verdict": defended_verdict, "features": features, "reason": reason}
