from remember import remember


def justify(train, car, verdict):
    """Explain a recommendation using the car's measured goals."""
    goals = (
        ("Lbs-", "Weight", "lb", False),
        ("Acc+", "Acceleration score", "", True),
        ("Mpg+", "Fuel economy", "mpg", True),
    )
    reference = [row for row in train if row["car_id"] != car["car_id"]]
    if not reference:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no other cars to compare with this one.",
        }

    # Place the car among the reference cars using the same three-goal
    # ranking as remember. In a tie, keep the requested verdict.
    ranked = remember(reference + [car], k=len(reference) + 1)["best_ids"]
    position = ranked.index(car["car_id"])
    middle = len(reference) // 2
    if position < middle:
        defended = "accept"
    elif position > middle:
        defended = "reject"
    else:
        defended = verdict

    reference_ids = [car_id for car_id in ranked if car_id != car["car_id"]]
    benchmark_id = reference_ids[(len(reference_ids) - 1) // 2]
    benchmark = next(row for row in reference if row["car_id"] == benchmark_id)

    features = []
    comparisons = []
    for column, label, unit, higher_is_better in goals:
        actual = car[column]
        typical = benchmark[column]
        if actual == typical:
            continue
        favorable = (actual > typical) == higher_is_better
        if favorable != (defended == "accept"):
            continue

        features.append(column)
        relation = "higher" if actual > typical else "lower"
        suffix = f" {unit}" if unit else ""
        comparisons.append(
            f"{label} is {relation} ({actual}{suffix} vs. {typical}{suffix})"
        )

    if comparisons:
        reason = (
            f"Compared with car {benchmark_id}, which ranks in the middle "
            f"of the comparison cars, "
            + ", and ".join(comparisons)
            + "."
        )
    else:
        reason = (
            f"The three measured goals give no edge for this verdict "
            f"against middle-ranked car {benchmark_id}."
        )
    return {"verdict": defended, "features": features, "reason": reason}
