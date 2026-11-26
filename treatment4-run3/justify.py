def justify(train, car, verdict):
    """Explain an accept or reject verdict using the car's measured goals."""
    goals = (
        ("Lbs-", "Weight", "lb", -1),
        ("Acc+", "Acceleration score", "", 1),
        ("Mpg+", "Fuel economy", "mpg", 1),
    )
    peers = [peer for peer in train if peer["car_id"] != car["car_id"]]
    evidence = []

    for name, label, unit, direction in goals:
        value = car[name]
        better = 0
        worse = 0
        for peer in peers:
            difference = direction * (value - peer[name])
            better += difference > 0
            worse += difference < 0

        score = better - worse
        if score:
            measurement = f"{value} {unit}" if unit else str(value)
            evidence.append((score, name, label, measurement, better, worse))

    total = sum(item[0] for item in evidence)
    if total > 0:
        verdict = "accept"
    elif total < 0:
        verdict = "reject"

    if not evidence:
        mpg = car["Mpg+"]
        if mpg >= 30:
            verdict = "accept"
            comparison = "meets"
        else:
            verdict = "reject"
            comparison = "falls below"
        return {
            "verdict": verdict,
            "features": ["Mpg+"],
            "reason": f"At {mpg} mpg, this car {comparison} the 30 mpg minimum.",
        }

    sign = 1 if verdict == "accept" else -1
    evidence.sort(key=lambda item: -abs(item[0]))
    features = []
    reasons = []
    for score, name, label, measurement, better, worse in evidence:
        if sign * score > 0:
            features.append(name)
            reasons.append(
                f"{label} ({measurement}) beats {better} and trails {worse} "
                "of the comparison cars."
            )

    return {"verdict": verdict, "features": features, "reason": " ".join(reasons)}
