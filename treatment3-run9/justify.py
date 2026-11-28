from statistics import median


def justify(train, car, verdict):
    """Explain a recommendation using the car's measured goals."""
    goals = (
        ("Lbs-", "weight", "lb", False),
        ("Acc+", "acceleration score", "", True),
        ("Mpg+", "fuel economy", "mpg", True),
    )

    if not train:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no comparison cars to support a recommendation.",
        }

    evidence = {"accept": [], "reject": []}
    for name, label, unit, higher_is_better in goals:
        typical = median(row[name] for row in train)
        value = car[name]
        if value == typical:
            continue

        higher = value > typical
        supported = "accept" if higher == higher_is_better else "reject"
        comparison = "above" if higher else "below"
        suffix = f" {unit}" if unit else ""
        evidence[supported].append(
            (
                name,
                f"{label} is {value}{suffix}, {comparison} the comparison "
                f"median of {typical}{suffix}",
            )
        )

    # Give each goal one vote and keep the requested verdict on a tie.
    opposite = "reject" if verdict == "accept" else "accept"
    if len(evidence[opposite]) > len(evidence[verdict]):
        verdict = opposite
    supporting = evidence[verdict]

    if supporting:
        comparisons = [comparison for _, comparison in supporting]
        reason = ". ".join(
            comparison[0].upper() + comparison[1:] for comparison in comparisons
        ) + "."
        if len(evidence["accept"]) == len(evidence["reject"]):
            reason += " The measured goals are evenly split."
    else:
        reason = "The car matches the comparison median on all three goals."

    return {
        "verdict": verdict,
        "features": [name for name, _ in supporting],
        "reason": reason,
    }
