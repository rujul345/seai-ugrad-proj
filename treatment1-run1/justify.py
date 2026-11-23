def justify(train, car, verdict):
    """Explain a recommendation using the car's goals and the training cars."""
    goals = (
        ("Lbs-", "weight", False),
        ("Acc+", "acceleration score", True),
        ("Mpg+", "fuel economy", True),
    )
    comparisons = []

    for column, label, higher_is_better in goals:
        value = car[column]
        lower = sum(other[column] < value for other in train)
        higher = sum(other[column] > value for other in train)
        better, worse = (lower, higher) if higher_is_better else (higher, lower)
        comparisons.append((column, label, value, better, worse))

    balance = sum(better - worse for _, _, _, better, worse in comparisons)
    defended = verdict
    if balance > 0:
        defended = "accept"
    elif balance < 0:
        defended = "reject"

    features = []
    reasons = []
    for column, label, value, better, worse in comparisons:
        supports = better > worse if defended == "accept" else worse > better
        if supports:
            features.append(column)
            reasons.append(
                f"its {label} of {value} beats {better} of {len(train)} "
                f"comparison cars and trails {worse}"
            )

    if reasons:
        recommendation = "I'd recommend it" if defended == "accept" else "I'd pass"
        reason = recommendation + " because " + "; ".join(reasons) + "."
        if balance == 0:
            reason += " The three measures are evenly balanced overall."
    elif train:
        reason = (
            "The car is equally often ahead and behind on each of weight, "
            "acceleration, and fuel economy, so these comparisons give no "
            "clear reason to change the requested verdict."
        )
    else:
        reason = "There are no comparison cars to support either verdict."

    return {"verdict": defended, "features": features, "reason": reason}