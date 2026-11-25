from statistics import median


def justify(train, car, verdict):
    peers = [other for other in train if other["car_id"] != car["car_id"]]
    mpg = car["Mpg+"]
    evidence = {
        "accept": [],
        "reject": [],
    }

    economy_verdict = "accept" if mpg >= 30 else "reject"
    comparison = "meets" if economy_verdict == "accept" else "falls below"
    evidence[economy_verdict].append(
        ("Mpg+", f"Fuel economy of {mpg} MPG {comparison} the 30 MPG target.")
    )

    if peers:
        weight = car["Lbs-"]
        typical_weight = median(other["Lbs-"] for other in peers)
        if weight < typical_weight:
            evidence["accept"].append(
                ("Lbs-", f"At {weight} lb, it is lighter than the median of {typical_weight} lb.")
            )
        elif weight > typical_weight:
            evidence["reject"].append(
                ("Lbs-", f"At {weight} lb, it is heavier than the median of {typical_weight} lb.")
            )

        acceleration = car["Acc+"]
        typical_acceleration = median(other["Acc+"] for other in peers)
        if acceleration < typical_acceleration:
            evidence["reject"].append(
                ("Acc+", f"Its acceleration score of {acceleration} is below the median of {typical_acceleration}.")
            )
        elif acceleration > typical_acceleration:
            evidence["accept"].append(
                ("Acc+", f"Its acceleration score of {acceleration} is above the median of {typical_acceleration}.")
            )

    opposite = "reject" if verdict == "accept" else "accept"
    defended = verdict if len(evidence[verdict]) >= len(evidence[opposite]) else opposite
    supporting = evidence[defended]
    return {
        "verdict": defended,
        "features": [column for column, _ in supporting],
        "reason": " ".join(sentence for _, sentence in supporting),
    }
