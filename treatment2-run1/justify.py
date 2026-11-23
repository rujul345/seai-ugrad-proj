from statistics import median


def justify(train, car, verdict):
    """Explain a defensible verdict using the car's measured goals."""
    goals = (
        ("Lbs-", "weight", 1),
        ("Acc+", "acceleration score", -1),
        ("Mpg+", "fuel economy", -1),
    )
    peers = [other for other in train if other["car_id"] != car["car_id"]]
    if not peers:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no other training cars to compare with this car.",
        }

    evidence = {"accept": [], "reject": []}
    scores = {"accept": 0, "reject": 0}
    for column, label, direction in goals:
        value = car[column]
        benchmark = median(other[column] for other in peers)
        advantage = direction * (benchmark - value)
        if advantage == 0:
            continue

        side = "accept" if advantage > 0 else "reject"
        better = sum(direction * (other[column] - value) > 0 for other in peers)
        worse = sum(direction * (other[column] - value) < 0 for other in peers)
        scores[side] += abs(better - worse)
        evidence[side].append((column, label, value, benchmark))

    if scores["accept"] > scores["reject"]:
        defended = "accept"
    elif scores["reject"] > scores["accept"]:
        defended = "reject"
    else:
        defended = verdict

    def describe(items):
        return ", ".join(
            f"{label} is {value:g} (median {benchmark:g})"
            for _, label, value, benchmark in items
        )

    supporting = evidence[defended]
    opposing = evidence["reject" if defended == "accept" else "accept"]
    if supporting:
        reason = "Compared with other training cars, " + describe(supporting) + "."
        if opposing:
            reason += " The trade-off is that " + describe(opposing) + "."
    else:
        reason = (
            "The car matches the other training cars' medians on weight, "
            "acceleration score, and fuel economy."
        )

    return {
        "verdict": defended,
        "features": [column for column, _, _, _ in supporting],
        "reason": reason,
    }