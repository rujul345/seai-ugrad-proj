from statistics import median


def justify(train, car, verdict):
    """Explain the recommendation supported by the car's measured goals."""
    mpg = car["Mpg+"]
    defensible_verdict = "accept" if mpg >= 30 else "reject"

    if defensible_verdict == "accept":
        reason = f"This car gets {mpg} MPG, which meets the 30 MPG minimum."
    else:
        reason = f"This car gets {mpg} MPG, which falls below the 30 MPG minimum."

    features = ["Mpg+"]
    if train:
        accepting = defensible_verdict == "accept"
        for column, label, maximize in (
            ("Lbs-", "weight", False),
            ("Acc+", "acceleration score", True),
        ):
            value = car[column]
            typical = median(row[column] for row in train)
            if value == typical:
                continue

            higher = value > typical
            favorable = higher == maximize
            if favorable == accepting:
                features.append(column)
                comparison = "above" if higher else "below"
                reason += (
                    f" Its {label} of {value} is {comparison}"
                    f" the training-set median of {typical}."
                )

    return {"verdict": defensible_verdict, "features": features, "reason": reason}
