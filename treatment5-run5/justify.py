from statistics import median

import ezr


def justify(train, car, verdict):
    """Explain a verdict using the car's measured goals and training benchmarks."""
    if not train:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "There are no comparison cars to judge the weight, acceleration, or fuel economy against.",
        }

    goals = ["Lbs-", "Acc+", "Mpg+"]
    table = ezr.Tbl([goals] + [[example[name] for name in goals] for example in train])
    benchmarks = [median(row[index] for row in table.rows) for index in range(len(goals))]
    differences = []

    for col, benchmark in zip(table.y, benchmarks):
        value = car[col.txt]
        car_gap = ezr.norm(col, value) - col.goal
        benchmark_gap = ezr.norm(col, benchmark) - col.goal
        differences.append(benchmark_gap ** 2 - car_gap ** 2)

    advantage = sum(differences)
    tolerance = 1e-12
    if abs(advantage) <= tolerance:
        return {
            "verdict": verdict,
            "features": [],
            "reason": "Taken together, the car's weight, acceleration, and fuel economy are about as good as the training-set medians.",
        }

    verdict = "accept" if advantage > 0 else "reject"
    sign = 1 if verdict == "accept" else -1
    ranked = sorted(range(len(goals)), key=lambda index: sign * differences[index], reverse=True)

    descriptions = [
        ("Weight", "lb", "lower"),
        ("Acceleration score", "", "higher"),
        ("Fuel economy", "mpg", "higher"),
    ]
    features = []
    evidence = []
    for index in ranked:
        if sign * differences[index] <= tolerance:
            continue
        name = goals[index]
        label, unit, preferred = descriptions[index]
        comparison = preferred if verdict == "accept" else (
            "higher" if preferred == "lower" else "lower"
        )
        suffix = f" {unit}" if unit else ""
        features.append(name)
        evidence.append(
            f"{label} is {car[name]}{suffix}, {comparison} than the "
            f"training-set median of {benchmarks[index]}{suffix}."
        )

    overall = "better" if verdict == "accept" else "worse"
    return {
        "verdict": verdict,
        "features": features,
        "reason": " ".join([
            f"Across weight, acceleration, and fuel economy, this car scores {overall} than the training-set benchmarks.",
            *evidence,
        ]),
    }
