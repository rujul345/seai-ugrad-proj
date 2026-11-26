from statistics import median


def justify(train, car, verdict):
    """Explain an accept or reject verdict using the car's measured goals."""
    goals = (
        ("Lbs-", "Weight", "lb", False),
        ("Acc+", "Acceleration score", "", True),
        ("Mpg+", "Fuel economy", "MPG", True),
    )
    evidence = {"accept": [], "reject": []}

    if train:
        for column, label, unit, higher_is_better in goals:
            value = car[column]
            benchmark = median(row[column] for row in train)
            if value == benchmark:
                continue

            side = "accept" if (value > benchmark) == higher_is_better else "reject"
            comparison = "above" if value > benchmark else "below"
            suffix = f" {unit}" if unit else ""
            detail = (
                f"{label} is {value}{suffix}, {comparison} the reference "
                f"median of {benchmark}{suffix}."
            )
            evidence[side].append((column, detail))

    if not evidence["accept"] and not evidence["reject"]:
        mpg = car["Mpg+"]
        meets_target = mpg >= 30
        context = (
            "All three measures match their reference medians."
            if train
            else "No reference cars are available for comparison."
        )
        comparison = "meets" if meets_target else "falls short of"
        return {
            "verdict": "accept" if meets_target else "reject",
            "features": ["Mpg+"],
            "reason": f"{context} At {mpg} MPG, the car {comparison} the 30 MPG target.",
        }

    other = "reject" if verdict == "accept" else "accept"
    if len(evidence[other]) > len(evidence[verdict]):
        verdict, other = other, verdict

    supporting = evidence[verdict]
    reason = " ".join(detail for _, detail in supporting)
    if evidence[other]:
        tradeoffs = " ".join(detail for _, detail in evidence[other])
        reason += f" There is a trade-off. {tradeoffs}"

    return {
        "verdict": verdict,
        "features": [column for column, _ in supporting],
        "reason": reason,
    }
